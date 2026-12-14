autowatch=1;inlets=1;outlets=1;mgraphics.init();mgraphics.relative_coords=0;mgraphics.autofill=0;
var feel=0,level=1,live=0;
function point(f,a){if(!live)return;feel=f;level=a;mgraphics.redraw();}
function sensors(v){live=v;mgraphics.redraw();}
function geom(){var w=mgraphics.size[0],h=mgraphics.size[1];return [w/2,37,50,w-50,h-34];}
function paint(){var g=mgraphics,p=geom(),cx=p[0],top=p[1],l=p[2],r=p[3],bot=p[4];g.set_source_rgb(.10,.14,.15);g.paint();g.move_to(cx,top);g.line_to(l,bot);g.line_to(r,bot);g.close_path();g.set_source_rgb(.21,.32,.32);g.fill_preserve();g.set_source_rgb(.55,.70,.66);g.stroke();
 function label(t,x,y){g.set_source_rgb(.94,.95,.92);g.select_font_face("Arial");g.set_font_size(14);g.move_to(x-g.text_measure(t)[0]/2,y);g.show_text(t);}
 label("Quiet hat · 2 & 4",cx,23);label("Brush ballad",l,bot+23);label("Funk",r,bot+23);
 var x=cx*(1-level)+(l+(r-l)*feel)*level,y=top+(bot-top)*level;g.set_source_rgb(.99,.74,.33);g.ellipse(x-7,y-7,14,14);g.fill();}
function place(x,y){if(live)return;var p=geom(),a=Math.max(0,Math.min(1,(y-p[1])/(p[4]-p[1]))),f=a>0?Math.max(0,Math.min(1,((x-(1-a)*p[0])/a-p[2])/(p[3]-p[2]))):feel;feel=f;level=a;mgraphics.redraw();outlet(0,"manualpoint",f,a);}
function onclick(x,y){place(x,y);}function ondrag(x,y,but){if(but)place(x,y);}
