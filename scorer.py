"""Semantic match score for a complete resume or posting, using contiguous WordPiece windows."""
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort
from pathlib import Path
MODEL_ID="sentence-transformers/all-MiniLM-L6-v2"
REVISION="1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
class Scorer:
    def __init__(self,model_dir):
        self.tokenizer=Tokenizer.from_file(str(Path(model_dir)/'tokenizer.json'))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        options=ort.SessionOptions()
        options.intra_op_num_threads=3
        options.inter_op_num_threads=1
        self.model=ort.InferenceSession(str(Path(model_dir)/'model.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
    def encode(self,text):
        tokens=self.tokenizer.encode(text,add_special_tokens=False).ids
        windows=[tokens[i:i+254] for i in range(0,len(tokens),254)]
        weighted=[]
        for window in windows:
            ids=np.array([[101,*window,102]],dtype=np.int64)
            args={'input_ids':ids,'attention_mask':np.ones_like(ids),'token_type_ids':np.zeros_like(ids)}
            embedding=self.model.run(None,args)[0][0].mean(axis=0)
            weighted.append(len(window)*embedding/np.linalg.norm(embedding))
        doc=np.sum(weighted,axis=0)
        return doc/np.linalg.norm(doc)
    def score(self,resumes,jobs):
        cv=np.stack([self.encode(t) for t in resumes]);jd=np.stack([self.encode(t) for t in jobs])
        return 50*(1+np.clip(cv@jd.T,-1,1))

