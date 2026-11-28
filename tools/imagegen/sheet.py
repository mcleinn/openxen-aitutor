import sys,glob
from PIL import Image
fs=sorted(glob.glob(f"out/{sys.argv[1]}_s*.png"));W=Image.new("RGB",(4*384,2*384))
for i,f in enumerate(fs):W.paste(Image.open(f).resize((384,384)),((i%4)*384,(i//4)*384))
W.save(f"out/sheet_{sys.argv[1]}.jpg",quality=90)
