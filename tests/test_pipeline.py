"""Data path, geometry math and distributed scheduling without a model or GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import numpy as np
from PIL import Image

from face_adapter.alignment import alignment, face_square
from face_adapter.identity import decode_scrfd, similarity
from face_adapter.data.pairs import digest, read_pairs, partition, sample, degrade
from face_adapter.planning import save_json, validate_outputs, Schedule, selection

CFG = json.loads((Path(__file__).resolve().parents[1]/'configs/degradation.json').read_text())


class PipelineTests(unittest.TestCase):
    def test_sharding(self):
        for total in [1, 2, 4, 5, 8, 21, 123]:
            for start in range(total):
                for limit in (0, 1, 9, 10, 211):
                    items = [i for rank in range(4) for i in selection(total, start, limit, rank, 4)]
                    self.assertEqual(sorted(items), list(range(start, min(total, start+limit) if limit else total)))

    def test_schedule_resume(self):
        for n in (4, 5, 8, 15, 300):
            ranks = [Schedule(n, 100, 4, r) for r in range(4)]
            for i in range(35):
                batch = [s.at(i) for s in ranks]
                self.assertEqual(len(set(batch)), 4)
                self.assertTrue(max(batch) < n)
                self.assertEqual(batch, [Schedule(n, 100, 4, r).at(i) for r in range(4)])

    def test_negative_inputs(self):
        for entry in [(0, 0, 1, 0, 1), (5, -1, 2, 0, 1), (3, 0, 0, 4, 4)]:
            with self.assertRaises(ValueError):
                selection(*entry)

    def test_capture_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            save_json(p/'cache.json', {'scale': 4})
            validate_outputs(p, {'scale': 4})
            with self.assertRaises(ValueError):
                validate_outputs(p, {'scale': 2})
            with self.assertRaises(ValueError):
                save_json(p/'cache.json', {'scale': float('nan')})
            validate_outputs(p, {'scale': 4})

    def test_asset_layout(self):
        from fetch_weights import locate
        names = ['ckpts/Turbo/dit.safetensors','ckpts/base/dit.safetensors']
        self.assertEqual(locate(names,'turbo/dit.safetensors'), names[0])
        with self.assertRaises(ValueError):
            locate(names, 'dit.safetensors')
        with self.assertRaises(ValueError):
            locate(names, 'TCDecoder.ckpt')

    def test_identity_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            for f in ['one.png', 'a.mp4', 'b.mp4']:
                (p/f).touch()
            path = p/'pairs.csv'
            header = 'identity,id,output_video,reference_images\n'
            row = 'A,1,a.mp4,one.png\n'
            path.write_text(header+row*2)
            rows, count = read_pairs(p, path, partition('A'))
            self.assertEqual(len(rows), 1)
            self.assertEqual(count['duplicates_in_split'], 1)
            self.assertEqual(rows[0]['key'], digest('a.mp4')[:20])
            for extra in ['B,2,b.mp4,one.png', 'B,2,a.mp4,two.png', 'A,2,../a.mp4,one.png',
                          'A,2,b.mp4,../one.png', ',2,b.mp4,one.png']:
                path.write_text(header+row+extra)
                with self.assertRaises(ValueError):
                    read_pairs(p, path, 'train')

    def test_detector_geometry(self):
        outputs = [np.zeros((2*(64//s)**2, d), dtype='f') for d in (1, 4, 10) for s in (8,16,32)]
        self.assertEqual(decode_scrfd(outputs, 64), [])
        outputs[0][18:20, 0] = [.8, .95]
        outputs[3][18:20, :] = 1
        faces = decode_scrfd(outputs, 64)
        self.assertEqual(len(faces), 1)
        np.testing.assert_allclose(faces[0]['bbox'], [0,0,16,16])
        np.testing.assert_allclose(faces[0]['kps'], 8)
        self.assertAlmostEqual(faces[0]['score'], .95)

    def test_tied_scores_never_match(self):
        from face_adapter.surface import associate
        self.assertFalse(associate([[.9], [.9]], margin=0))

    def test_camera(self):
        template = np.random.default_rng(2).standard_normal((5, 3))
        uv = template[:, :2]*51 + [45, 33]
        uv[:, 1] = 99-uv[:, 1]
        warp = alignment(template, uv, 100)
        np.testing.assert_allclose(warp@np.array([45, 66, 1]), [111.5, 111.5], atol=1e-4)
        expected = np.array([[1., -2., 3.], [2., 1., 11.]])
        target = np.column_stack([uv, np.ones(5)]) @ expected.T
        np.testing.assert_allclose(similarity(uv, target), expected, atol=1e-5)
        with self.assertRaises(ValueError):
            alignment(template, np.ones((5,2)), 10)

    def test_square(self):
        patch, points = face_square(Image.new('RGB',(160,120)),
            dict(bbox=[10., 10., 60., 90.], kps=np.array([[34.5,49.5]])))
        self.assertEqual(patch.size, (512,512))
        np.testing.assert_allclose(points, [[255.5,255.5]])

    def test_degradation(self):
        frames = [Image.new('RGB',(128,96), (128,130,132))]*3
        cfg = dict(CFG, noise_sigma_255=[9, 9])
        f, meta = degrade(frames, cfg, 4, np.random.default_rng(101))
        g, other = degrade(frames, cfg, 4, np.random.default_rng(101))
        self.assertEqual(meta, other)
        self.assertEqual(meta['lq_size'], (32,24))
        np.testing.assert_array_equal(np.stack(f), np.stack(g))
        self.assertFalse(np.array_equal(f[0], f[1]))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'ffmpeg/ffprobe unavailable')
    def test_real_video_roundtrip(self):
        external_video = os.getenv('FVSR_TEST_VIDEO')
        external_reference = os.getenv('FVSR_TEST_REFERENCE')
        if bool(external_video) != bool(external_reference):
            self.fail('Set both FVSR_TEST_VIDEO and FVSR_TEST_REFERENCE or neither')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            if external_video:
                video = Path(external_video).resolve()
                photo = Path(external_reference).resolve()
                self.assertTrue(video.is_file())
                self.assertTrue(photo.is_file())
            else:
                video = p/'in.mkv'
                photo = p/'photo.png'
                Image.new('RGB', (40,40)).save(photo)
                subprocess.run(['ffmpeg','-loglevel','error','-f','lavfi','-i','testsrc2=s=96x64:r=8',
                                '-frames:v','13','-c:v','ffv1',str(video)], check=True)
            info = json.loads(subprocess.check_output([
                'ffprobe','-v','error','-select_streams','v:0','-show_entries',
                'stream=width,height,nb_frames','-of','json',str(video)]))
            stream = info['streams'][0]
            width, height, count = stream['width'], stream['height'], int(stream['nb_frames'])
            ratio = min(128/width, 128/height)
            expected_content = [round(width*ratio), round(height*ratio)]
            record = dict(video=video, refs=[photo])
            a = sample(record, (128,128), 9, CFG, 4, 123, False)
            self.assertEqual(a['start_frame'], (count-9)//2)
            self.assertEqual(len(a['lq']), 9)
            self.assertEqual(a['degradation']['content_size'], expected_content)
            self.assertEqual(a['hq'][0].size, (128,128))
            with self.assertRaises(ValueError):
                sample(record, (128,128), count+1, CFG, 4, 123, False)
