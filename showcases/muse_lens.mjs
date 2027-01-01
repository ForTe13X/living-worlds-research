// SPDX-License-Identifier: MIT
// Depth of field for the tracking rehearsal. Render scene-linear colour and
// depth together. The optical centre, aspect and focus all come from USD.
import * as T from 'three';

export function trackingLens(renderer){
  if(!renderer.extensions.has('EXT_color_buffer_float'))return null;
  const size=new T.Vector2();
  const frame=new T.WebGLRenderTarget(1,1,{
    type:T.HalfFloatType,generateMipmaps:true,minFilter:T.LinearMipmapLinearFilter,
    samples:Math.min(4,renderer.capabilities.maxSamples),
    depthTexture:new T.DepthTexture(1,1)
  });
  const geometry=new T.BufferGeometry();
  geometry.setAttribute('position',new T.Float32BufferAttribute([-1,-1,0,3,-1,0,-1,3,0],3));
  const uniforms={
    plate:{value:frame.texture},depth:{value:frame.depthTexture},size:{value:size},
    focus:{value:1},radius:{value:0},clip:{value:new T.Vector2()}
  };
  const glass=new T.ShaderMaterial({
    uniforms,depthTest:false,depthWrite:false,
    vertexShader:`
      varying vec2 st;
      void main(){
        st=position.xy*.5+.5;
        gl_Position=vec4(position,1.);
      }`,
    fragmentShader:`
      uniform sampler2D plate,depth;
      uniform vec2 size,clip;
      uniform float focus,radius;
      varying vec2 st;

      float blur(vec2 uv){
        float z=2.*texture(depth,uv).r-1.;
        float inverseMetres=(z+clip.x)/clip.y;
        return radius*(1.-focus*inverseMetres);
      }

      void main(){
        vec3 sum=textureLod(plate,st,0.).rgb;
        float amount=blur(st);
        float reach=min(40.,abs(amount));
        if(reach>.65){
          // A mip-filtered disk keeps the small practicals legible. Reject
          // near, focused edges when sampling the street behind the hair.
          float level=max(0.,log2(reach*.39));
          sum=textureLod(plate,st,level).rgb;
          float total=1.;
          vec2 dir=vec2(1.,0.);
          for(int i=0;i<24;i++){
            dir=mat2(-.737369,.675490,-.675490,-.737369)*dir;
            float offset=reach*sqrt((float(i)+.5)/24.);
            vec2 uv=st+dir*(offset/size);
            float other=blur(uv);
            float w=amount<0.?1.:smoothstep(-.75,1.,other-offset);
            sum+=textureLod(plate,uv,level).rgb*w;
            total+=w;
          }
          sum/=total;
        }
        gl_FragColor=vec4(sum,1.);
        #include <colorspace_fragment>
      }`
  });
  const screen=new T.Mesh(geometry,glass);
  screen.frustumCulled=false;
  const ortho=new T.OrthographicCamera(-1,1,1,-1,0,1);

  return function expose(scene,camera,row){
    renderer.getDrawingBufferSize(size);
    frame.setSize(size.x,size.y);
    const p=camera.projectionMatrix.elements;
    const focal=row.mm*.001;
    // The thin-lens circle of confusion has diameter f² |1−s/z| / (N(s−f)).
    // Horizontal sensor width is 2f / P00. Convert its radius to pixels.
    uniforms.radius.value=size.x*p[0]*focal/(4*row.stop*(row.focus-focal));
    uniforms.focus.value=row.focus;
    uniforms.clip.value.set(p[10],p[14]);
    renderer.setRenderTarget(frame);
    renderer.render(scene,camera);
    renderer.setRenderTarget(null);
    renderer.render(screen,ortho);
  };
}
