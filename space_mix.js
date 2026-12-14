autowatch=1;inlets=1;outlets=3;
var position=1,amount=1,goal=1,pending=1,feel=0;
function target(f,a){feel=f;pending=Math.max(0,Math.min(1,a));outlet(1,"point",feel,pending);}
var reference=0;function refmode(v){reference=v;}
function step(s){if(s%4===0)goal=pending;
 var d=goal-position;position+=Math.max(-1/32,Math.min(1/32,d));amount=1-Math.pow(1-position,1.6);outlet(1,"point",feel,pending);
 if(!reference&&s%8===4&&amount<1){var velocity=Math.round(32*(1-amount));if(velocity>0)outlet(2,velocity);}}
function list(n,v){if(amount>=1){outlet(0,n,v);return;}if(amount<=0||Math.random()>Math.sqrt(amount))return;
 var vel=Math.round(v*Math.sqrt(amount));if(vel>0)outlet(0,n,vel);}
