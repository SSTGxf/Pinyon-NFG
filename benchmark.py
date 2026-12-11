"""Pinyon NFG phase 0: explicit-device interpolation feasibility test."""
import argparse
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image


def frames(w, h, files=None):
    if files:
        return [np.asarray(Image.open(p).convert('RGB').resize((w,h), Image.Resampling.BILINEAR), dtype=np.float32)/255 for p in files]
    y,x = np.mgrid[:h,:w]
    bg = np.stack([x/max(w-1,1), y/max(h-1,1), (x//32%2)*.3+.2], axis=-1).astype(np.float32)
    a,b = bg.copy(),bg.copy()
    s=max(1,min(w,h)//5)
    for f,start in [(a,w//4),(b,w//4+w//10)]:
        f[h//3:h//3+s,start:start+s] = [1,.1,.1]
    return [a,b]


def stats(samples):
    return {k: round(float(v),3) for k,v in {'mean_ms':np.mean(samples),'p50_ms':np.percentile(samples,50),'p95_ms':np.percentile(samples,95),'max_ms':max(samples)}.items()}


def blend_model(ov,w,h):
    from openvino import opset13 as ops
    a=ops.parameter([1,3,h,w],np.float16,name='frame0')
    b=ops.parameter([1,3,h,w],np.float16,name='frame1')
    out=ops.multiply(ops.add(a,b),ops.constant(np.float16(.5)))
    return ov.Model([out],[a,b],'blend_control')


def to_input(ov,port,img):
    shape=tuple(port.shape)
    if shape==(1,3,*img.shape[:2]): arr=img.transpose(2,0,1)[None]
    elif shape==(1,*img.shape): arr=img[None]
    else: raise ValueError(f'Unsupported RGB input shape {shape}; expected NCHW or NHWC at selected resolution')
    dt=port.element_type
    if dt not in (ov.Type.f16,ov.Type.f32): raise ValueError('Only float16/float32 RGB inputs supported')
    return np.ascontiguousarray(arr,dtype=np.float16 if dt==ov.Type.f16 else np.float32)


def to_image(output,h,w):
    x=np.asarray(output)
    if x.shape==(1,3,h,w): x=x[0].transpose(1,2,0)
    elif x.shape==(1,h,w,3): x=x[0]
    else: raise ValueError(f'Unsupported output shape: {x.shape}')
    if not np.isfinite(x).all(): raise ValueError('Output has nonfinite values')
    return x.astype(np.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=1280); p.add_argument('--height',type=int,default=720)
    p.add_argument('--device',nargs='+',default=['CPU','GPU','NPU']); p.add_argument('--iterations',type=int,default=120)
    p.add_argument('--warmup',type=int,default=10); p.add_argument('--model',type=Path,help='Optional exported ONNX or OpenVINO IR midpoint model: 2 RGB inputs, 1 RGB output, [0,1]')
    p.add_argument('--frames',nargs=2,type=Path); p.add_argument('--out',type=Path,default=Path('results'))
    args=p.parse_args()
    if min(args.width,args.height,args.iterations)<1 or args.warmup<0: p.error('Invalid dimensions or iteration count')
    import openvino as ov
    core=ov.Core(); devices=core.available_devices
    args.out.mkdir(parents=True,exist_ok=True)
    imgs=frames(args.width,args.height,args.frames)
    for i,img in enumerate(imgs): Image.fromarray((img*255).round().astype(np.uint8)).save(args.out/f'input{i}.png')
    report={'platform':platform.platform(),'openvino':ov.__version__,'available_devices':devices,'resolution':[args.width,args.height],'mode':'external_midpoint_model' if args.model else 'blend_control_not_neural','model':str(args.model) if args.model else None,'results':{}}
    print('Available devices:',devices,flush=True)
    print('Mode:',report['mode'],flush=True)
    for device in args.device:
        if device not in devices and not any(d.startswith(device+'.') for d in devices):
            report['results'][device]={'status':'unavailable'}; print(device,'unavailable'); continue
        try:
            model=core.read_model(str(args.model)) if args.model else blend_model(ov,args.width,args.height)
            if len(model.inputs)!=2 or len(model.outputs)!=1: raise ValueError('Expected exactly two RGB inputs and one RGB output')
            start=time.perf_counter(); compiled=core.compile_model(model,device,{'PERFORMANCE_HINT':'LATENCY'}); compile_ms=(time.perf_counter()-start)*1000
            req=compiled.create_infer_request()
            data={i:to_input(ov,port,img) for i,(port,img) in enumerate(zip(compiled.inputs,imgs))}
            for _ in range(args.warmup): req.infer(data)
            times=[]
            for _ in range(args.iterations):
                start=time.perf_counter(); req.infer(data); out=np.array(req.get_output_tensor(0).data,copy=True); times.append((time.perf_counter()-start)*1000)
            image=to_image(out,args.height,args.width)
            if not args.model:
                err=float(np.max(np.abs(image-(imgs[0]+imgs[1])*.5)))
                if err>.005: raise ValueError(f'Blend validation failed (max error {err})')
            else: err=None
            Image.fromarray((np.clip(image,0,1)*255).round().astype(np.uint8)).save(args.out/f'{device.replace(".","_")}_mid.png')
            row={'status':'ok','device_name':str(core.get_property(device,'FULL_DEVICE_NAME')),'compile_ms':round(compile_ms,2),**stats(times),'blend_max_abs_error':err}
            row['p95_below_15ms']=row['p95_ms']<15
            report['results'][device]=row; print(device,json.dumps(row),flush=True)
        except Exception as exc:
            report['results'][device]={'status':'error','message':str(exc)}; print(device,'ERROR:',exc,flush=True)
        finally:
            (args.out/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.out/'benchmark.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Report:',args.out/'benchmark.json')
    return 0 if any(r['status']=='ok' for r in report['results'].values()) else 1

if __name__=='__main__': sys.exit(main())
