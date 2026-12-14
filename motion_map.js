// Input from the two shoe/head-compatible imu2osc streams, resampled on a common clock.
autowatch=1; inlets=1; outlets=5;
var imu={head:{g:[0,0,0],last:0},foot:{g:[0,0,0],last:0}};
var profiles={},capture=null,windowFrames=[],quietSince=0,feel=.0,live=0,bpm=82,lastEmit=-1,lastStatus="",lastPair=[0,0];
function status(s){if(s!==lastStatus){lastStatus=s;outlet(2,"set",s);}}
function ingest(k,args){var sensor=imu[k],addr=String(args[0]).replace("/imu/",""),v=Number(args[1]);if(!isFinite(v))return;
 if(/^G[XYZ]$/.test(addr))sensor.g["XYZ".indexOf(addr.charAt(1))]=v;
 if(addr==="angZ"){sensor.frame=sensor.g.slice();sensor.last=Date.now();}}
function head(){ingest("head",arguments);} function foot(){ingest("foot",arguments);} function torso(){ingest("foot",arguments);}
function dot(a,b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
function minus(a,b){return a.map(function(v,i){return v-b[i];});}
function avg(a){return a.reduce(function(x,y){return x+y;},0)/a.length;}
function meanvec(frames,k){return [0,1,2].map(function(i){return avg(frames.map(function(f){return f[k][i];}));});}
function calibrate(k){if(["still","sway","nod"].indexOf(k)<0)return;
 if(k==="sway"&&!profiles.still || k==="nod"&&!profiles.sway){status("Calibrate in order: still, sway, nod.");return;}
 capture={k:k,start:Date.now(),frames:[]};windowFrames=[];status("Recording "+k+" for 6 seconds");}
// Unit-trace second moment of six gyro axes. Cross terms retain how the
// two sensors move together, including opposite rotation on a mounted axis.
function signature(frames,still){
 var shape=[],power=0;
 for(var i=0;i<36;i++)shape[i]=0;
 for(var k=0;k<frames.length;k++){
  var x=minus(frames[k][1],still.h).concat(minus(frames[k][2],still.t));
  for(var j=0;j<6;j++){
   power+=x[j]*x[j];
   for(var l=0;l<6;l++)shape[6*j+l]+=x[j]*x[l];
  }
 }
 return {shape:shape.map(function(v){return v/Math.max(power,1e-9);}),level:Math.sqrt(power/frames.length)};
}
function finish(c){
 var frames=c.frames;
 if(frames.length<90){status("Too few paired readings. Check both streams and retry.");return;}
 if(c.k==="still"){
  var still={h:meanvec(frames,1),t:meanvec(frames,2)};
  still.noise=Math.max(.35,signature(frames,still).level);
  profiles={still:still};
 }else{
  var example=signature(frames,profiles.still);
  if(example.level<=1.1*profiles.still.noise){status("Movement near still level. Check sensors and retry "+c.k+".");return;}
  profiles[c.k]=example;
  if(c.k==="sway") delete profiles.nod;
 }
 status(c.k==="nod"?"Calibrated: enable Sensors when ready.":c.k==="still"?"Still captured. Record sway next.":"Sway captured. Record nod next.");
}
var height=1,lastMotionTime=0,region=0,candidate=0,dwell=0;
function glide(current,target,dt,rate){
 var diff=target-current;
 if(Math.abs(diff)<.012 && target>0 && target<1)return current;
 return current+Math.max(-dt*rate,Math.min(dt*rate,diff*(1-Math.exp(-dt/.55))));
}
function sensors(v){lastMotionTime=0;region=0;candidate=0;dwell=0;live=Number(v)!==0;quietSince=0;windowFrames=[];lastEmit=-1;status(live?"Listening for calibrated motion":"Manual triangle");}
function tempo(v){bpm=Math.max(50,Math.min(160,Number(v)||85));}
function manualpoint(f,a){if(live)return;feel=clamp(f);height=clamp(a);emit(feel,height);}
function clamp(v){return Math.max(0,Math.min(1,v));}
function emit(f,a){var pct=Math.round(100*f);if(pct!==lastEmit){outlet(0,"slider",pct/100);lastEmit=pct;}outlet(1,"target",f,a);}
var monitorTime=0;
function monitor(sensor,label,port,now){
 var text=label+" · waiting for data";
 if(sensor.frame && now-sensor.last<700){
  var speed=Math.sqrt(dot(sensor.frame,sensor.frame));
  text=label+" · live · "+Math.round(speed)+" deg/s";
 }
 outlet(port,"set",text);
}
function bang(){
 var stamp=Date.now();
 if(stamp-monitorTime>=150){monitorTime=stamp;monitor(imu.head,"Head",3,stamp);monitor(imu.foot,"Torso",4,stamp);}
var now=Date.now(),h=imu.head,t=imu.foot;
 if(!h.frame||!t.frame||now-Math.min(h.last,t.last)>220||Math.abs(h.last-t.last)>100){
  windowFrames=[];quietSince=0;candidate=region;dwell=0;if(capture){if(now-capture.start>6500){capture=null;status("Calibration failed: check both sensor streams.");}}else if(live)status("Sensor stream missing: holding mix");return;}
 if(lastPair[0]===h.last&&lastPair[1]===t.last)return;lastPair=[h.last,t.last];
 var f=[now,h.frame,t.frame];if(capture){capture.frames.push(f);if(now-capture.start>=6000){var c=capture;capture=null;finish(c);}return;}
 if(!live)return;if(!profiles.nod){status("Record still, sway and nod first.");return;}
 windowFrames.push(f);
 while(windowFrames.length && now-windowFrames[0][0]>800)windowFrames.shift();
 if(windowFrames.length<4)return;
 var p=profiles,measured=signature(windowFrames,p.still),noise=p.still.noise;
 var dt=lastMotionTime?Math.min(.1,Math.max(0,(now-lastMotionTime)/1000)):0;lastMotionTime=now;
 if(measured.level>1.2*noise){
  var projection=0,separation=0;
  for(var i=0;i<36;i++){
   var delta=p.nod.shape[i]-p.sway.shape[i];
   projection+=(measured.shape[i]-p.sway.shape[i])*delta;
   separation+=delta*delta;
  }
  // Preserve an ambiguous midpoint, while giving partial sway matches more reach.
  var raw=.5+(projection-.5*separation)/Math.max(.003,separation);
  // Distinct enter and leave thresholds keep an established groove stable.
  var wanted=region;
  if(raw>=.66)wanted=1;
  else if(raw<=.34)wanted=-1;
  else if((region===1 && raw<.52)||(region===-1 && raw>.48))wanted=0;
  if(wanted!==candidate){candidate=wanted;dwell=0;}
  dwell+=dt;
  if(dwell>=.38)region=candidate;
  var target=region===1?1:region===-1?0:.5;
  feel=glide(feel,target,dt,.32);

 }
 else {candidate=region;dwell=0;}
 var typical=(1-feel)*p.sway.level+feel*p.nod.level;
 var level=clamp((measured.level-noise)/Math.max(.1,typical-noise));
 height=glide(height,level,dt,.36);
 emit(feel,height);
 status(level<.035?"Still: settling":"Tracking head and torso together");
}
