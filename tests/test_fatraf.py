import copy
import tempfile
import unittest
from pathlib import Path
from dataclasses import replace

import numpy as np
import torch

from fatraf.data import load_npz, window_labels
from fatraf.federation import (
    FederationConfig, LocalData, aggregate, assess, calibrate, initialize,
    load_artifact, load_detector, local_update, read_training, save_artifact,
    save_detector, stage,
)
from fatraf.metrics import evaluate, kqp
from fatraf.models import MultiHeadAttention, make_autoencoder_model


def series(n, shift=0.0, channels=1):
    t = np.arange(n) / 5
    return np.stack([np.sin(t + i) + shift for i in range(channels)], axis=1).astype("float32")


class FederationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.config = FederationConfig(window=12, latent=6, width=8, batch_size=16,
                                      auto_rounds=1, rounds=1, dropout=0.2)
        cls.raw = {"a": series(80), "b": series(96, 3)}
        cls.base = initialize(cls.config, 1, cls.raw)
        cls.updates = [local_update(cls.base, c, data) for c, data in cls.raw.items()]
        cls.mid, cls.report = aggregate(cls.base, cls.updates)
        cls.next_updates = [local_update(cls.mid, c, data) for c, data in cls.raw.items()]
        cls.final, _ = aggregate(cls.mid, cls.next_updates)

    def test_rounds_counts(self):
        self.assertEqual(stage(self.base), "ae")
        self.assertEqual(stage(self.mid), "reconstructor")
        self.assertEqual(stage(self.final), "complete")
        self.assertEqual(self.report["clients"], {"a": int(80*.8)-11, "b": int(96*.8)-11})

    def test_weighted_average(self):
        a,b = self.updates
        for key in self.base["ae"]:
            expected = (a["state"][key].double()*a["count"] + b["state"][key].double()*b["count"])/(a["count"]+b["count"])
            torch.testing.assert_close(self.mid["ae"][key], expected.float(), rtol=0, atol=1e-7)
        self.assertTrue(any(not torch.equal(self.mid["ae"][k], self.base["ae"][k]) for k in self.base["ae"]))

    def test_frozen_autoencoder(self):
        for key in self.mid["ae"]:
            self.assertTrue(torch.equal(self.mid["ae"][key], self.final["ae"][key]))
        self.assertTrue(any(not torch.equal(self.mid["reconstructor"][k], self.final["reconstructor"][k])
                            for k in self.mid["reconstructor"]))

    def test_order_invariant(self):
        new, _ = aggregate(self.base, self.updates[::-1])
        for key in new["ae"]:
            self.assertTrue(torch.equal(new["ae"][key], self.mid["ae"][key]))

    def test_no_alias(self):
        base = copy.deepcopy(self.base)
        new, _ = aggregate(base, self.updates)
        for part in ("ae", "reconstructor"):
            for key in base[part]:
                self.assertNotEqual(base[part][key].data_ptr(), new[part][key].data_ptr())
                self.assertTrue(torch.equal(base[part][key], self.base[part][key]))

    def test_duplicate_missing(self):
        for updates in ([self.updates[0]], [self.updates[0]]*2):
            with self.assertRaises(ValueError):
                aggregate(self.base, updates)

    def test_replay_and_unknown(self):
        with self.assertRaises(ValueError):
            aggregate(self.mid, self.updates)
        with self.assertRaises(ValueError):
            local_update(self.base, "unknown", self.raw["a"])
        with self.assertRaises(ValueError):
            local_update(self.final, "a", self.raw["a"])

    def test_same_stage_different_session(self):
        other = initialize(self.config, 1, self.raw)
        with self.assertRaises(ValueError):
            aggregate(other, self.updates)

    def test_bad_update(self):
        for field, value in (("count", 0), ("count", True), ("count", 1.5),
                             ("losses", [float("nan")]), ("client", "intruder"),
                             ("base", "wrong")):
            with self.subTest(field=field,value=value):
                bad = dict(self.updates[0], **{field:value})
                with self.assertRaises(ValueError):
                    aggregate(self.base, [bad, self.updates[1]])

    def test_bad_tensor(self):
        for defect in ("nan","shape","dtype","key"):
            bad = copy.deepcopy(self.updates[0])
            key = next(iter(bad["state"]))
            value = bad["state"][key]
            if defect == "nan":
                value.flatten()[0] = float("nan")
            elif defect == "shape":
                bad["state"][key] = value.flatten()[:1]
            elif defect == "dtype":
                bad["state"][key] = value.double()
            else:
                del bad["state"][key]
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                aggregate(self.base, [bad, self.updates[1]])

    def test_immutable_buffer(self):
        bad = copy.deepcopy(self.next_updates[0])
        key = next(k for k in bad["state"] if k.endswith(".pe"))
        bad["state"][key] += 1
        with self.assertRaises(ValueError):
            aggregate(self.mid, [bad, self.next_updates[1]])

    def test_calibration_no_leakage(self):
        raw = self.raw["a"].copy()
        local = LocalData.from_training(raw, self.config, 1)
        raw[int(len(raw)*.8):] += 999
        changed = LocalData.from_training(raw, self.config, 1)
        np.testing.assert_array_equal(local.center, changed.center)
        np.testing.assert_array_equal(local.scale, changed.scale)
        torch.testing.assert_close(local.fit, changed.fit, rtol=0, atol=0)
        self.assertFalse(np.array_equal(local.calibration, changed.calibration))
        u = local_update(self.base, "a", raw)
        for key in u["state"]:
            torch.testing.assert_close(u["state"][key], self.updates[0]["state"][key], rtol=0, atol=0)

    def test_calibrate_and_score(self):
        with self.assertRaises(ValueError):
            calibrate(self.mid, "a", self.raw["a"])
        detector,count = calibrate(self.final, "a", self.raw["a"])
        self.assertEqual(count, 5)
        test = series(30)
        labels = np.zeros(30)
        labels[17] = 1
        arrays, report = assess(detector, test, labels)
        flipped, _ = assess(detector, test, 1-labels)
        np.testing.assert_array_equal(arrays["score"], flipped["score"])
        np.testing.assert_array_equal(arrays["alarm"], flipped["alarm"])
        np.testing.assert_array_equal(arrays["end"], np.arange(11,30))
        np.testing.assert_array_equal(arrays["label"], window_labels(labels,12))
        self.assertEqual(report["windows"],19)

    def test_save_reload(self):
        detector, _ = calibrate(self.final, "a", self.raw["a"])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"checkpoint.pt"
            save_artifact(p,self.final)
            restored = load_artifact(p)
            new_detector,_ = calibrate(restored, "a", self.raw["a"])
            save_detector(p,new_detector,"a")
            loaded = load_detector(p)
            np.testing.assert_array_equal(detector.score(series(32)), loaded.score(series(32)))
            self.assertEqual(detector.threshold,loaded.threshold)

    def test_training_only_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"data.npz"
            np.savez(p,training=self.raw["a"])
            np.testing.assert_array_equal(read_training(p),self.raw["a"])
            with self.assertRaises(ValueError):
                load_npz(p)

    def test_input_validation(self):
        for data in (series(10), series(80,channels=2), np.full((80,1),np.nan)):
            with self.assertRaises(ValueError):
                local_update(self.base,"a",data)
        with self.assertRaises(ValueError):
            initialize(self.config,1,["a","a"])
        with self.assertRaises(ValueError):
            replace(self.config, rounds=0)
        with self.assertRaises(ValueError):
            replace(self.config,lr=float("nan"))

    def test_mask_hidden_targets(self):
        from fatraf.federation import restore
        _, _, d = restore(self.final)
        d.eval()
        z = torch.randn(4,self.config.latent,1)
        changed = z.clone()
        changed[:,d.hidden] += 100
        torch.testing.assert_close(d.predict_hidden(z),d.predict_hidden(changed),rtol=0,atol=0)

    def test_cache_equivalence(self):
        config = replace(self.config,cache_mb=0)
        changed = dict(self.mid,config=vars(config))
        update = local_update(changed,"a",self.raw["a"])
        ref = self.next_updates[0]
        self.assertAlmostEqual(update["losses"][-1],ref["losses"][-1],places=5)
        # Different matrix batch layouts can change tiny gradients (and thus
        # Adam moments), even for functionally redundant parameters.
        from fatraf.federation import restore
        _, _, a = restore(self.mid)
        _, _, b = restore(self.mid)
        a.reconstructor.load_state_dict(update["state"])
        b.reconstructor.load_state_dict(ref["state"])
        a.eval(); b.eval()
        z = a.encoder(LocalData.from_training(self.raw["a"], self.config, 1).fit[:16])
        torch.testing.assert_close(a.predict_hidden(z),b.predict_hidden(z),rtol=2e-3,atol=2e-3)

    def test_transformer_decoded_kqp(self):
        config=replace(self.config,model="transformer",layers=1,score_space="decoded",
                       method="kqp",heads=2)
        raw={c:series(len(v),channels=3) for c,v in self.raw.items()}
        state=initialize(config,3,raw)
        for _ in range(2):
            state,_=aggregate(state,[local_update(state,c,v) for c,v in raw.items()])
        detector,_=calibrate(state,"a",raw["a"])
        result=detector.score(series(30,channels=3))
        self.assertTrue(np.isfinite(result).all())
        self.assertTrue((result>=0).all())


class ModelMetricTests(unittest.TestCase):
    def test_attention_all_projections(self):
        attn=MultiHeadAttention(2,8,0.2)
        x=torch.randn(3,5,8)
        attn(x).square().mean().backward()
        for module in attn.linears:
            self.assertGreater(module.weight.grad.abs().sum().item(),0)
        attn.eval()
        torch.testing.assert_close(attn(x),attn(x),rtol=0,atol=0)

    def test_decoder_negative_and_eval(self):
        model=make_autoencoder_model(12,6,1,0.5).eval()
        with torch.no_grad():
            model.decoder.linears[-1].weight.zero_()
            model.decoder.linears[-1].bias.fill_(-1)
        x=torch.randn(2,12,1)
        self.assertTrue((model(x)==-1).all())

    def test_unadjusted_metrics(self):
        result=evaluate([.1,.9,.2,.3],[0,1,1,0],.5)
        self.assertEqual((result["tp"],result["fn"],result["fp"]),(1,1,0))
        self.assertAlmostEqual(result["f1"],2/3)
        self.assertIsNone(evaluate([1,2],[0,0],1)["roc_auc"])

    def test_kqp_range(self):
        for q in (.01,.05,.5,.99):
            self.assertGreaterEqual(kqp([1,2,3],q),1)
            self.assertLessEqual(kqp([1,2,3],q),3)


if __name__=="__main__":
    unittest.main()
