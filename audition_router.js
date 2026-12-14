inlets=1;outlets=2;var mode=0,voice=0;
function refmode(v){mode=v;}
function list(p,v){if(!mode){outlet(0,p,v);return;}voice=voice%32+1;outlet(1,"target",voice);outlet(1,p,v);}
