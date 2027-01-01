// SPDX-License-Identifier: MIT
// The actor arrives in a different GLB from the set. Both are sampled at
// 96 Hz in Houdini, including the same extra hold at the end of the take.
import * as T from 'three';

function floats(text,count){
  const raw=atob(text);
  if(raw.length!==4*count)throw Error('The performance has a different clock');
  return new Float32Array(Uint8Array.from(raw,c=>c.charCodeAt(0)).buffer);
}

function gesture({nodes,shapes,mixer,action},target){
  const overrides=new Map(),base=action.getClip();
  for(const [key,encoded] of Object.entries(target.joints)){
    const name=nodes.get(key).name+'.quaternion';
    overrides.set(name,t=>new T.QuaternionKeyframeTrack(name,t.times,floats(encoded,4*t.times.length)));
  }
  for(const [key,controls] of Object.entries(target.eyes)){
    const eye=shapes.find(o=>o.userData.sourcePath.endsWith('/'+key));
    const name=eye.name+'.morphTargetInfluences';
    overrides.set(name,t=>{
      // Keep the blink, smile and colour tracks. The two independent
      // aim channels converge on the folded keel at arm's length.
      const curve=t.clone(),stride=t.getValueSize();
      for(const [id,encoded] of Object.entries(controls)){
        const joint=eye.morphTargetDictionary[id];
        if(!Number.isInteger(joint))throw Error('The player has no aim shape '+id);
        const values=floats(encoded,t.times.length);
        for(let i=0;i<values.length;i++)curve.values[stride*i+joint]=values[i];
      }
      return curve;
    });
  }
  let count=0;
  const tracks=base.tracks.map(t=>{
    if(!overrides.has(t.name))return t;
    count++;
    return overrides.get(t.name)(t);
  });
  if(count!==overrides.size)throw Error('The gesture needs the recorded walking rig');
  const play=mixer.clipAction(new T.AnimationClip('Papillon',base.duration,tracks));
  play.setLoop(T.LoopOnce,1);
  play.clampWhenFinished=true;
  return play;
}

export function flight(scene,animations){
  const {gestures}=scene.userData;
  const body=scene.getObjectByName('Papillon');
  const mixer=new T.AnimationMixer(body);
  const curves=new Map(animations.map(clip=>{
    const action=mixer.clipAction(clip).setLoop(T.LoopOnce,1);
    action.clampWhenFinished=true;
    return [clip.name,action];
  }));
  body.traverse(o=>{
    if(!o.isMesh)return;
    o.castShadow=true;
    o.receiveShadow=true;
    // Pigment printed on both sides of thin paper catches the sky
    // through the back when the wing turns away from the key.
    const m=o.material;
    if(m.name==='Gilt'){
      m.metalness=.24;
      m.color.setScalar(1.35);
    }else{
      m.color.setScalar(1.21);
      m.onBeforeCompile=shader=>{
        shader.fragmentShader=shader.fragmentShader.replace('#include <emissivemap_fragment>',`
          #include <emissivemap_fragment>
          totalEmissiveRadiance+=.34*diffuseColor.rgb;
        `);
      };
    }
  });
  body.removeFromParent();
  const actions=new WeakMap();
  return {
    action(actor,stamp){
      if(!actions.has(actor))actions.set(actor,gesture(actor,gestures[stamp]));
      return actions.get(actor);
    },
    attach({model},stamp,tick){
      // The model carries the same recentering as the camera. Keep the
      // moving paper in its depth buffer, including the finger shadows.
      mixer.stopAllAction();
      curves.get(stamp).reset().play();
      mixer.setTime(Math.fround(tick/24));
      model.add(body);
      return body;
    }
  };
}
