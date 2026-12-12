"""Pinyon NFG: neural 2x video interpolation and live desktop preview."""
import argparse
import json
import time
from pathlib import Path
from collections import deque
import numpy as np
from nfg_model import Rife, TiledRife

def summary(samples):
    if not samples:
        return {}
    return {k:round(float(v),3) for k,v in dict(mean=np.mean(samples),p50=np.percentile(samples,50),p95=np.percentile(samples,95),max=np.max(samples)).items()}

def save_report(args, engine, mode, infer, total, **extra):
    path=Path(args.report)
    path.parent.mkdir(parents=True,exist_ok=True)
    report=dict(mode=mode,device=engine.device,resolution=[engine.width,engine.height],
        compile_ms=engine.compile_ms,
        execution_devices=engine.execution_devices,
        neural_frames=len(infer),inference_ms=summary(infer),pipeline_ms=summary(total),**extra)
    if args.motion_size:
        report.update(model="rife49_single_pass_block0", motion_resolution=args.motion_size,
                      warp_backend="OpenCV CPU", p95_below_15ms=bool(np.percentile(total,95)<15) if total else None)
    elif isinstance(engine, TiledRife):
        report.update(tile_resolution=engine.tile_size, padded_tile_resolution=[engine.w,engine.h],
                      tiles_per_frame=len(engine.rows) * len(engine.columns))
    else:
        report['padded_resolution'] = [engine.w,engine.h]
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2),flush=True)

def resize_rgb(cv, bgr, engine):
    return cv.cvtColor(cv.resize(bgr,(engine.width,engine.height),interpolation=cv.INTER_AREA),cv.COLOR_BGR2RGB)

def benchmark(args, engine, cv):
    from benchmark import frames
    out=Path(args.report).parent
    out.mkdir(parents=True,exist_ok=True)
    if args.frames:
        raw=[cv.imread(x) for x in args.frames]
        if any(x is None for x in raw): raise ValueError("Cannot read input images")
        a,b=[resize_rgb(cv,x,engine) for x in raw]
    else:
        a,b=[np.rint(x*255).astype(np.uint8) for x in frames(engine.width,engine.height)]
    for _ in range(args.warmup):
        engine.interpolate(a,b)
    inf=[]; total=[]
    for _ in range(args.iterations):
        mid,i,t=engine.interpolate(a,b)
        inf.append(i); total.append(t)
    for name,img in (("frame0",a),("frame1",b),("neural_midpoint",mid)):
        if not cv.imwrite(str(out/(name+".png")),cv.cvtColor(img,cv.COLOR_RGB2BGR)):
            raise RuntimeError("Failed to write test image")
    save_report(args,engine,"rife_benchmark",inf,total)

def video(args, engine, cv):
    if Path(args.input).resolve()==Path(args.output).resolve():
        raise ValueError("Input and output must be different files")
    cap=cv.VideoCapture(args.input)
    writer=None; inf=[]; total=[]; count=0
    start=time.perf_counter()
    try:
        if not cap.isOpened(): raise RuntimeError("Cannot open input video")
        fps=cap.get(cv.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps<=0: raise RuntimeError("Invalid input FPS")
        ok,frame=cap.read()
        if not ok: raise RuntimeError("No input frames")
        prev=resize_rgb(cv,frame,engine)
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        writer=cv.VideoWriter(args.output,cv.VideoWriter_fourcc(*"mp4v"),fps*2,(engine.width,engine.height))
        if not writer.isOpened(): raise RuntimeError("Cannot create output video; use even dimensions and MP4")
        def write(rgb):
            writer.write(cv.cvtColor(rgb,cv.COLOR_RGB2BGR))
        write(prev); count=1
        while True:
            ok,frame=cap.read()
            if not ok: break
            curr=resize_rgb(cv,frame,engine)
            mid,i,t=engine.interpolate(prev,curr)
            inf.append(i);total.append(t)
            write(mid);write(curr);count+=2
            prev=curr
            if len(inf)%30==0: print("Generated",len(inf),"neural frames",flush=True)
        # Repeat final native frame to preserve source duration at exactly 2x FPS.
        write(prev);count+=1
    finally:
        cap.release()
        if writer is not None: writer.release()
    save_report(args,engine,"video",inf,total,source_fps=fps,output_fps=2*fps,output_frames=count,elapsed_s=time.perf_counter()-start,output=args.output)

def live(args,engine,cv):
    # CPU staging is intentional in phase 1. This is a separate preview, NOT a swapchain hook.
    import threading
    import queue
    import mss
    left,top,w,h=args.region
    if min(w,h)<1: raise ValueError("Capture region must have positive dimensions")
    x,y=args.preview
    if x < left+w and x+engine.width+32 > left and y < top+h and y+engine.height+80 > top:
        raise ValueError("Preview must be outside capture region (use a second monitor or side-by-side windows)")
    q=queue.Queue(maxsize=2);stop=threading.Event();errors=[]; counts={"captured":0,"dropped":0}
    def capture():
        try:
            with mss.mss() as sct:
                seq=0; last=None; period=1/args.fps; next_at=time.perf_counter()
                while not stop.is_set():
                    raw=np.asarray(sct.grab(dict(left=left,top=top,width=w,height=h)))
                    rgb=resize_rgb(cv,raw[:,:,:3],engine)
                    if last is None or not np.array_equal(last,rgb):
                        seq+=1;counts["captured"]+=1;last=rgb
                        try:q.put_nowait((seq,rgb))
                        except queue.Full:
                            try:q.get_nowait();counts["dropped"]+=1
                            except queue.Empty:pass
                            q.put_nowait((seq,rgb))
                    next_at=max(next_at+period,time.perf_counter())
                    stop.wait(max(0,next_at-time.perf_counter()))
        except Exception as exc:
            errors.append(str(exc));stop.set()
    name="Pinyon NFG | separate preview | Q to stop"
    cv.namedWindow(name,cv.WINDOW_AUTOSIZE);cv.moveWindow(name,x,y)
    cv.imshow(name,np.zeros((engine.height,engine.width,3),np.uint8));cv.waitKey(1)
    half=1/(args.fps*2);inf=deque(maxlen=10000);total=deque(maxlen=10000)
    shown=generated=0;prev=None
    worker=threading.Thread(target=capture,daemon=True);worker.start()
    start=time.perf_counter();last_log=start
    def present(frame):
        cv.imshow(name,cv.cvtColor(frame,cv.COLOR_RGB2BGR))
        return (cv.waitKey(1)&255) not in (ord("q"),27)
    try:
        while not stop.is_set():
            try: seq,curr=q.get(timeout=.05)
            except queue.Empty:
                if cv.waitKey(1)&255 in (ord("q"),27):break
                continue
            if prev is None:
                if not present(curr):break
                shown+=1;prev=(seq,curr);continue
            if seq!=prev[0]+1:
                # Discontinuous capture: never interpolate across dropped pairs.
                if not present(curr):break
                shown+=1;prev=(seq,curr);continue
            mid,i,t=engine.interpolate(prev[1],curr)
            inf.append(i);total.append(t)
            if not present(mid):break
            generated+=1;shown+=1
            stop.wait(half)
            if not present(curr):break
            shown+=1;prev=(seq,curr)
            now=time.perf_counter()
            if now-last_log>=2:
                print(f"captured={counts['captured']} dropped={counts['dropped']} generated={generated} preview_updates/s={shown/(now-start):.1f} p95_pipeline_ms={summary(total).get('p95')}",flush=True)
                last_log=now
    except KeyboardInterrupt:
        pass
    finally:
        stop.set();worker.join(timeout=2);cv.destroyAllWindows()
        elapsed=max(time.perf_counter()-start,1e-6)
        save_report(args,engine,"live_preview",list(inf),list(total),**counts,generated_total=generated,preview_updates=shown,preview_updates_per_second=shown/elapsed,capture_error=errors or None)
    if errors: raise RuntimeError(errors[0])

def main():
    import cv2 as cv
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="NPU",choices=["NPU","CPU","GPU"])
    p.add_argument("--width",type=int,default=640);p.add_argument("--height",type=int,default=360)
    p.add_argument("--tile-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"))
    p.add_argument("--motion-size", nargs=2, type=int, metavar=("WIDTH", "HEIGHT"),
                   help="Single-stage RIFE with host warping, dimensions in multiples of 64")
    p.add_argument("--model",type=Path);p.add_argument("--report",default="results/nfg.json")
    sub=p.add_subparsers(dest="mode",required=True)
    b=sub.add_parser("benchmark");b.add_argument("--iterations",type=int,default=30);b.add_argument("--warmup",type=int,default=3);b.add_argument("--frames",nargs=2)
    v=sub.add_parser("video");v.add_argument("--input",required=True);v.add_argument("--output",required=True)
    l=sub.add_parser("live");l.add_argument("--region",nargs=4,type=int,required=True,metavar=("X","Y","W","H"));l.add_argument("--preview",nargs=2,type=int,required=True,metavar=("X","Y"));l.add_argument("--fps",type=float,default=30)
    args=p.parse_args()
    if args.mode=="benchmark" and (args.iterations<1 or args.warmup<0):p.error("Invalid iteration counts")
    if args.mode=="live" and not 1<=args.fps<=120:p.error("Capture FPS must be 1 to 120")
    if args.motion_size:
        if args.tile_size or args.model:
            p.error("--motion-size requires the bundled RIFE architecture without tiling")
        from coarse_rife import CoarseRife
        engine = CoarseRife(args.device, args.width, args.height, args.motion_size)
    elif args.tile_size:
        engine = TiledRife(args.device, args.width, args.height, args.model, args.tile_size)
    else:
        engine=Rife(args.device,args.width,args.height,args.model)
    {"benchmark":benchmark,"video":video,"live":live}[args.mode](args,engine,cv)

if __name__=="__main__":
    main()
