// SPDX-License-Identifier: MIT
import {Vector2} from 'three';

// Re-expose the same cameras at print resolution. The live window can
// contain bars between screenings. Only the exposed gates go into the PNG.
export function sheetSize(width,height,count,stacked,limit){
  const cols=stacked?1:count,rows=stacked?count:1;
  const w=cols*width,h=rows*height;
  const ratio=Math.min(Math.min(limit,3840)/Math.max(w,h),Math.sqrt((3840*2160)/(w*h)));
  const x=Math.max(1,Math.floor(width*ratio+1e-7)),y=Math.max(1,Math.floor(height*ratio+1e-7));
  return {x,y,w:x*cols,h:y*rows};
}

function paper(canvas,evening){
  const w=canvas.width,h=canvas.height,ctx=canvas.getContext('2d',{alpha:false});
  const [x,y]=evening?[.44,.42]:[.43,.36];
  ctx.save();
  // Match the fitting room's farthest-corner ellipse, including the
  // warm falloff at the sides. All actor pixels come from the 3D draw.
  ctx.translate(w*x,h*y);
  ctx.scale(w*(1-x),h*(1-y));
  const light=ctx.createRadialGradient(0,0,0,0,0,Math.SQRT2);
  light.addColorStop(0,evening?'#4c4b50':'#f1e6d6');
  light.addColorStop(evening?.56:.47,evening?'#242938':'#e1d2bc');
  light.addColorStop(1,evening?'#11131c':'#c8b496');
  ctx.fillStyle=light;
  ctx.fillRect(-1,-1,2,2);
  ctx.restore();
  if(!evening){
    ctx.save();
    ctx.scale(w,h);
    const floor=ctx.createLinearGradient(0,.77,0,1);
    floor.addColorStop(0,'#f8f1e000');floor.addColorStop(1,'#fff5ec66');
    ctx.globalAlpha=.35;
    ctx.fillStyle=floor;
    ctx.fillRect(0,0,1,1);
    ctx.restore();
    const angle=18*Math.PI/180,cs=Math.cos(angle),sn=Math.sin(angle),d=(w*cs+h*sn)/2;
    const panel=ctx.createLinearGradient(w/2-d*cs,h/2-d*sn,w/2+d*cs,h/2+d*sn);
    panel.addColorStop(.04,'#61472a33');panel.addColorStop(.30,'#61472a00');
    panel.addColorStop(.72,'#58422e00');panel.addColorStop(1,'#58422e44');
    ctx.fillStyle=panel;ctx.globalAlpha=.35;ctx.fillRect(0,0,w,h);ctx.globalAlpha=1;
  }
  return ctx;
}

export async function saveStill(renderer,draw,evening,name){
  const gl=renderer.getContext();
  const limit=Math.min(renderer.capabilities.maxTextureSize,gl.getParameter(gl.MAX_RENDERBUFFER_SIZE),
    ...gl.getParameter(gl.MAX_VIEWPORT_DIMS));
  const frame=document.createElement('canvas');
  const restore=renderer.getSize(new Vector2());
  const ratio=renderer.getPixelRatio();
  try{
    draw(limit);
    if(gl.isContextLost()||!gl.drawingBufferWidth||!gl.drawingBufferHeight)throw Error('Graphics unavailable');
    const screen=renderer.domElement;
    frame.width=screen.width;frame.height=screen.height;
    if(gl.drawingBufferWidth!==frame.width||gl.drawingBufferHeight!==frame.height)throw Error('Print too large');
    // Copy before returning control to the browser. There is no need for a
    // preserved WebGL buffer or a second copy of the Hero rig and its maps.
    paper(frame,evening).drawImage(screen,0,0);
  }finally{
    renderer.setDrawingBufferSize(restore.x,restore.y,ratio);
    draw();
  }
  const blob=await new Promise(resolve=>frame.toBlob(resolve,'image/png'));
  frame.width=frame.height=1;
  if(!blob)throw Error('No PNG');
  const link=document.createElement('a');
  link.download=name+'.png';
  link.href=URL.createObjectURL(blob);
  try{link.click();}finally{setTimeout(()=>URL.revokeObjectURL(link.href),30000);}
}
