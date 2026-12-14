import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('PyTorch is required for the training/integration suite')
from face_adapter.fixtures import fixture
from face_adapter.flash import Injection,tail_net,find_tap
from face_adapter.model import FaceAdapter,tensors,insert,write_live,load_adapter
from face_adapter.objective import clip_objective,full_features
from face_adapter import cache,kernel as k
from make_smoke_cache import generate


class TorchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        torch.set_num_threads(1)
        self.ref,self.obs=fixture(channels=16)
        self.net=FaceAdapter(channels=16)
        self.r=tensors(self.ref)
        self.o=tensors(self.obs)

    def test_rotation_and_coefficient_layout(self):
        from face_adapter.reconstruction import rotation, coefficient_net
        from torchvision.models import resnet50
        from scipy.spatial.transform import Rotation
        angles = torch.tensor([-.21, .32, -.43])
        expected = Rotation.from_euler('xyz', angles.numpy()).as_matrix()
        np.testing.assert_allclose(rotation(angles).numpy(), expected, atol=2e-6)
        trunk = resnet50(weights=None)
        trunk.fc = torch.nn.Identity()
        state = {'backbone.'+k: v for k,v in trunk.state_dict().items()}
        for i, size in enumerate([80,64,80,3,27,2,1]):
            state[f'final_layers.{i}.weight'] = torch.zeros(size,2048,1,1)
            state[f'final_layers.{i}.bias'] = torch.full((size,), float(i))
        net = coefficient_net(state)
        out = net(torch.zeros(1,3,48,48))[0]
        self.assertEqual(out.shape, (150,))
        self.assertEqual(out[[0,80,144,147,149]].tolist(), [0,1,3,5,6])

    def test_same_forward_as_numpy(self):
        p=k.init_parameters(channels=16)
        c=k.constants()
        kv=k.bank(self.ref,p,c,np)
        d,g=k.frame(self.obs['feat'],self.obs,kv,p,c,np)
        delta,gate=self.net(self.r,[self.o])[0]
        np.testing.assert_allclose(delta.detach().numpy(),k.synthesize(d,c['ac']),atol=3e-6)
        np.testing.assert_allclose(gate.detach().numpy(),g,atol=3e-6)

    def test_gradient_and_weight_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'cache'
            generate(root)
            tail,sig=cache.load_tail(root,'cpu')
            batch=cache.read(cache.paths(root,'train')[0],sig)
            optimizer=torch.optim.AdamW(self.net.parameters(),lr=1.e-3)
            loss,_=clip_objective(self.net,tail,batch)
            loss.backward()
            for name,p in self.net.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(torch.isfinite(p.grad).all(),name)
            self.assertGreater(self.net.p['log_scale'].grad.abs().sum().item(),0.)
            self.assertTrue(all(p.grad is None for p in tail.parameters()))
            optimizer.step()
            state=dict(format=cache.FORMAT,adapter=self.net.state_dict(),architecture=self.net.cfg)
            cache.atomic_save(state,root/'adapter.pt')
            new,_=load_adapter(root/'adapter.pt')
            for a,b in zip(self.net.parameters(),new.parameters()):
                torch.testing.assert_close(a,b)

    def test_live_vs_cached_and_outside(self):
        feature=full_features(self.o)
        d,g=self.net(self.r,[self.o])[0]
        delta=d*g[:,:,None]
        candidate=insert(feature,self.o['indices'],delta)
        live=feature.clone()
        with torch.no_grad():
            write_live(live[0],self.o,delta)
        torch.testing.assert_close(live,candidate)
        tail=tail_net(16)
        diff=(tail(live)-tail(feature))[0]
        self.assertEqual(diff[:,~self.o['mask']].abs().max().item(),0.)

    def test_hook_alignment_without_reference(self):
        for n in (1,5,13,16,17,29,34):
            hook=Injection()
            for _ in range(n):
                hook.push([])
            for _ in range((n+4)//2):
                x=torch.randn(2,16,16,16)
                expected=x.clone()
                hook(None,None,x)
                self.assertTrue(torch.equal(expected,x))
            hook.finish()

    def test_history_reset(self):
        frames=[self.o,dict(self.o,t=1,feat=-self.o['feat']),dict(self.o,t=3)]
        out=self.net(self.r,frames)
        torch.testing.assert_close(out[0][1],out[2][1])

    def test_false_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'cache'
            generate(root)
            tail,sig=cache.load_tail(root,'cpu')
            files=cache.paths(root,'test')
            sample=cache.read(files[0],sig)
            with self.assertRaises(ValueError):
                cache.wrong_reference(sample,sample)
            wrong=cache.negative_for(sample,files,0,sig)
            loss,_=clip_objective(self.net,tail,wrong,negative=True)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    @unittest.skipUnless(os.getenv('FLASH_ROOT'),'Set FLASH_ROOT to the official repository for real decoder tests')
    def test_upstream_tcdecoder_and_our_tail(self):
        import importlib.util
        fp=Path(os.environ['FLASH_ROOT'])/'inference/decoders/tiny_model.py'
        spec=importlib.util.spec_from_file_location('official_tiny_model',fp)
        mod=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        dec=mod.TAEHV(None,channels=[16]*4,latent_channels=784).eval()
        tap,tail=find_tap(dec)
        replica=tail_net(16)
        replica.load_state_dict(tail.state_dict(),strict=True)
        z=torch.randn(1,4,16,6,6)
        cond=torch.randn(1,3,13,48,48)
        with torch.inference_mode():
            baseline=dec.decode_video(z,parallel=False,cond=cond)
            dec.clean_mem()
            trace=Injection(capture=True)
            for i in range(13):
                trace.push([dict(self.obs,t=i)])
            handle=tap.register_forward_hook(trace)
            try:
                native=dec.decode_video(z,parallel=False,cond=cond)
            finally:
                handle.remove()
            trace.finish()
            self.assertTrue(torch.equal(baseline,native))
            self.assertEqual(len(trace.cached),13)
            for frame in trace.cached:
                torch.testing.assert_close(replica(full_features(frame))[0],native[0,frame['t']],atol=1e-5,rtol=1e-5)
            dec.clean_mem()
            hook=Injection([self.net.encode(self.r)],self.net)
            for i in range(13):
                hook.push([dict(self.obs,t=i)])
            handle=tap.register_forward_hook(hook)
            try:
                guided=dec.decode_video(z,parallel=False,cond=cond)
            finally:
                handle.remove()
            hook.finish()
            delta,g=self.net(self.r,[trace.cached[0]])[0]
            expected=replica(insert(full_features(trace.cached[0]),self.o['indices'],delta*g[:,:,None]))
            torch.testing.assert_close(expected[0],guided[0,0],atol=1e-5,rtol=1e-5)
            self.assertGreater((guided-native).abs().max().item(),0.)


if __name__=='__main__':
    unittest.main()
