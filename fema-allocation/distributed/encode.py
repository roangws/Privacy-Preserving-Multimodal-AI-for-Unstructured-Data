"""Encode only public class vocabulary with a pinned local text model."""
import argparse
import hashlib
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SHA = '197a32965d4b1105faf060417baa899e193fb73cd401f42ec9295234d5553d79'


def main(model, cache, out):
    with (model/'model.safetensors').open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != SHA:
            raise ValueError('checkpoint')
    with np.load(cache,allow_pickle=False) as source:
        labels = source['names'].tolist()
    if len(set(labels)) != len(labels) or len(labels)!=223:
        raise ValueError('vocabulary')
    torch.set_num_threads(5)
    torch.manual_seed(113)
    enc = SentenceTransformer(str(model), device='cpu', local_files_only=True,
                              trust_remote_code=False, config_kwargs={'vision_config': None,
                                                                     'audio_config': None})
    enc.float().eval()
    vectors = []
    for key in ('','Classification','SearchQuery'):
        prompt = enc.prompts[key] if key else ''
        values = enc.encode(labels, prompt=prompt, normalize_embeddings=True, batch_size=16,
                            show_progress_bar=False, convert_to_numpy=True)
        if values.shape!=(223,768) or not np.isfinite(values).all():
            raise ValueError('text encoder')
        vectors.append(values.astype(np.float64))
    v = np.mean(vectors, axis=0)
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    if not np.isfinite(v).all() or len(np.unique(v,axis=0))!=223:
        raise ValueError('class vectors')
    with out.open('xb') as stream:
        np.savez(stream, text=v, names=np.array(labels))
    print('Encoded 223 class labels with three fixed prompts on CPU.')


if __name__=='__main__':
    p = argparse.ArgumentParser()
    for name in ('model','cache','out'):
        p.add_argument(name,type=Path)
    main(**vars(p.parse_args()))
