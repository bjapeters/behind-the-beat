"""Run with the official GMD MIDI zip to regenerate the fitting matrix."""
import sys,io,zipfile
import numpy as np
import mido
from evaluate import features
groups=[[35,36],[37,38,40],[22,42,44],[26,46],[43,58],[45,47],[48,50],[49,52,55,57],[51,53,59]]
voices=[36,38,42,46,43,45,50,49,69]
rows=[]
with zipfile.ZipFile(sys.argv[1]) as z:
 for path in sorted(z.namelist()):
  if not path.endswith('_beat_4-4.mid') or '/drummer1/' in path or '/drummer8/' in path:continue
  m=mido.MidiFile(file=io.BytesIO(z.read(path)));t=0;parts={}
  for n in mido.merge_tracks(m.tracks):
   t+=n.time
   if n.type!='note_on' or not n.velocity:continue
   pos=t*4/m.ticks_per_beat;step=int(pos+.5);window,s=divmod(step,32)
   voice=next((v for v,g in zip(voices,groups) if n.note in g),None)
   if voice:parts.setdefault(window,[]).append([s,voice,n.velocity/127,(pos-step)/4])
  for k,events in parts.items():
   if k and k<max(parts) and k%3==1 and len(events)>=8:rows.append(features(events))
np.savez_compressed('training.npz',x=np.array(rows,dtype=np.float32))
