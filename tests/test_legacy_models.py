"""Regression tests for the two patched legacy model primitives."""
import importlib.util
from pathlib import Path
import unittest

import torch

MODEL_PATH=Path(__file__).resolve().parents[1]/"FedML-Server/FedML/fedml_api/model"


def load_model(name):
    spec=importlib.util.spec_from_file_location(name, MODEL_PATH/name/(name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LegacyPrimitiveTests(unittest.TestCase):
    def test_attention_uses_key_and_value(self):
        module=load_model("transformer")
        q=torch.tensor([[[[1.,0.]]]])
        k=torch.tensor([[[[1.,0.],[0.,1.]]]])
        v=torch.tensor([[[[3.,5.],[7.,9.]]]])
        actual, weights=module.attention(q,k,v,"cpu")
        expected=(q@k.transpose(-1,-2)/2**.5).softmax(-1)
        torch.testing.assert_close(weights,expected)
        torch.testing.assert_close(actual,expected@v)

    def test_transformer_eval_dropout(self):
        module=load_model("transformer")
        model=module.MultiHeadAttention(2,8,"cpu",dropout=.8).eval()
        x=torch.randn(2,5,8)
        torch.testing.assert_close(model(x,x,x),model(x,x,x),rtol=0,atol=0)

    def test_autoencoder_eval_and_linear_decoder(self):
        module=load_model("autoencoder")
        model=module.create_autoencoder(12,6,2,dropout=.8).eval()
        x=torch.randn(3,12,2)
        torch.testing.assert_close(model(x),model(x),rtol=0,atol=0)
        with torch.no_grad():
            model.decoder.linears[-1].weight.zero_()
            model.decoder.linears[-1].bias.fill_(-1)
        self.assertTrue((model(x)==-1).all())


if __name__=="__main__":
    unittest.main()
