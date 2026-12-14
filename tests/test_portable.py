"""No torch, model assets or network required. Runs the production numerical kernel."""
import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
from face_adapter import surface as s,kernel as k
from face_adapter.fixtures import fixture
from evaluate import compare


class Portable(unittest.TestCase):
    def setUp(self):
        self.ref,self.obs=fixture()
        self.p=k.init_parameters()
        self.c=k.constants()

    def compute(self,ref=None,obs=None,chunk=91):
        o=obs or self.obs
        kv=k.bank(ref or self.ref,self.p,self.c,np)
        d,g=k.frame(o['feat'],o,kv,self.p,self.c,np,chunk=chunk)
        return k.synthesize(d,self.c['ac'])*g[:,:,None]

    def test_mean_and_chunk_partition(self):
        x=self.compute()
        self.assertGreater(abs(x).max(),0)
        np.testing.assert_allclose(x.mean(1),0,atol=3e-7)
        np.testing.assert_allclose(x,self.compute(chunk=99999),atol=3.e-6)

    def test_rope_original_translation_and_norm(self):
        rng=np.random.default_rng(4)
        q=rng.normal(size=(17,4,24))
        v=rng.normal(size=q.shape)
        pos=rng.normal(size=(17,3))
        def rot(t,p):
            return k.rotate(t,p,self.p,self.c,np)
        np.testing.assert_allclose(np.linalg.norm(rot(q,pos),axis=-1),np.linalg.norm(q,axis=-1))
        before=(rot(q,pos)*rot(v,pos+.23)).sum(-1)
        after=(rot(q,pos+1)*rot(v,pos+1.23)).sum(-1)
        np.testing.assert_allclose(before,after,atol=1.e-9)

    def test_geometry_affects_retrieval(self):
        base=self.compute()
        self.p['log_scale']+=.9
        self.assertGreater(float(abs(base-self.compute()).max()),1.e-6)

    def test_singleton_attention_is_insensitive_to_rope(self):
        o=dict(self.obs,neighbors=self.obs['neighbors'][:,:1],distance=self.obs['distance'][:,:1])
        self.assertEqual(s.support_stats([o])['multi_key_fraction'],0.)
        self.assertGreater(s.support_stats([self.obs])['multi_key_fraction'],.95)
        before=self.compute(obs=o)
        self.p['log_scale']+=.9
        np.testing.assert_allclose(before,self.compute(obs=o),atol=1.e-7)

    def test_zero_reference_and_zero_trust(self):
        self.assertFalse(self.compute(dict(self.ref,value=self.ref['value']*0)).any())
        self.assertFalse(self.compute(obs=dict(self.obs,trust=self.obs['trust']*0)).any())

    def test_visibility_and_missing_surfaces(self):
        xyz=np.full((48,48,3),1.e4,dtype='f')
        for mask in (np.ones((48,48)),np.zeros((48,48))):
            self.assertIsNone(s.match_surface(xyz,mask,self.ref,s.build_tree(self.ref)))

    def test_soft_mask_pooling(self):
        xyz=np.ones((8,8,3),dtype='f')
        m=np.eye(8,dtype='f')*.5
        pos,valid=s.pool_xyz(xyz*m[...,None],m,4)
        np.testing.assert_allclose(pos[valid>0],1.)
        self.assertFalse(pos[valid==0].any())

    def test_assignment(self):
        self.assertEqual(s.associate([[.86,.50],[.41,.78]]),[(0,0,.86),(1,1,.78)])
        self.assertFalse(s.associate([[.51,.50]]))
        self.assertFalse(s.associate([[.81],[.79]]))
        self.assertFalse(s.associate([[.01]]))
        self.assertFalse(s.associate(np.zeros((0,0))))

    def test_overlap_and_disjoint_people(self):
        a=self.obs
        b=dict(a,person=1)
        self.assertEqual(s.reject_overlap([a,b],48,48),[])
        b['box']=(48,0,96,48)
        self.assertEqual(len(s.reject_overlap([a,b],48,96)),2)

    def test_frozen_tail_support(self):
        from scipy.ndimage import maximum_filter
        mask=self.obs['mask']
        written=np.zeros_like(mask)
        addresses=np.stack(k.pixel_indices(self.obs['indices'],mask.shape[1]),-1)
        written.ravel()[addresses.ravel()]=True
        self.assertFalse((maximum_filter(written,size=7) & ~mask).any())

    def test_pixel_addresses(self):
        a=np.stack(k.pixel_indices(np.array([0,1,4,7]),8),-1)
        np.testing.assert_array_equal(a,[[0,1,8,9],[2,3,10,11],[16,17,24,25],[22,23,30,31]])

    def test_finite_difference_gate_gradient(self):
        y=self.compute()
        self.p['bias']+=.002
        yp=self.compute()
        self.p['bias']-=.004
        ym=self.compute()
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(float(abs(yp-ym).max()/.004),.0001)

    def test_numpy_fit_shared_basis_and_reload(self):
        # Exact least-squares fit of the last projection using synthetic targets.
        # This checks a trainable sub-problem, not the PyTorch optimizer or a pretrained network.
        obs=self.obs
        kv=k.bank(self.ref,self.p,self.c,np)
        original=self.p['basis'].copy()
        self.p['basis']=np.eye(8,dtype='f')
        features,gate=k.frame(obs['feat'],obs,kv,self.p,self.c,np)
        coeff=features*gate[:,:,None]
        x=coeff.reshape(-1,8)
        target=x @ (original*.4)
        before=np.mean((x@original-target)**2)
        self.p['basis']=np.linalg.lstsq(x,target,rcond=None)[0]
        after=np.mean((x@self.p['basis']-target)**2)
        self.assertLess(after,before*.01)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fit.npz'
            np.savez(path,**self.p)
            with np.load(path,allow_pickle=False) as arch:
                self.p=dict(arch)
            y=self.compute()
            np.testing.assert_allclose(y,k.synthesize(target.reshape(-1,3,128),self.c['ac']),atol=2.e-6)

    def test_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folders=[Path(tmp)/str(i) for i in range(4)]
            for folder in folders:
                folder.mkdir()
            for t in range(3):
                a=np.full((16,16,3),120,dtype='uint8')
                b=a.copy()
                b[4:12,4:12]=90+t
                mask=np.uint8(b!=a)*255
                for folder,img in zip(folders,[a,b,a,mask]):
                    Image.fromarray(img).save(folder/f'{t}.png')
            report=compare(*folders)
            self.assertEqual(report['background_change_mae'],0.)
            self.assertGreater(report['guided_face_psnr'],report['base_face_psnr'])


if __name__=='__main__':
    unittest.main()
