import sys, numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
img_path, prompt, out_prefix = sys.argv[1], sys.argv[2], sys.argv[3]
img=Image.open(img_path).convert("RGB"); W,H=img.size
model=build_sam3_image_model(); proc=Sam3Processor(model)
st=proc.set_image(img); out=proc.set_text_prompt(state=st, prompt=prompt)
masks,scores=out["masks"],out["scores"]
def npy(x): return x.detach().cpu().numpy() if hasattr(x,"detach") else np.asarray(x)
masks=npy(masks); scores=npy(scores)
if masks.ndim==4: masks=masks[:,0]
binm = masks>0.5 if masks.max()<=1.0 else masks>0
keep=[i for i,s in enumerate(scores) if s>0.5] or [int(np.argmax(scores))]
M=np.zeros((H,W),bool)
for i in keep: M|=binm[i]
print("scores",np.round(scores,3).tolist(),"coverage",round(float(M.mean()),3))
Image.fromarray((M*255).astype("uint8")).save(out_prefix+"_mask.png")
arr=np.asarray(img).copy(); arr[~M]=255
Image.fromarray(arr).save(out_prefix+"_cutout.png")
print("saved",out_prefix+"_mask.png",out_prefix+"_cutout.png")
