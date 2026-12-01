import * as THREE from './three.module.js';
const scene=new THREE.Scene();scene.background=new THREE.Color(0xe7e9eb);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,2));renderer.shadowMap.enabled=true;document.getElementById('view').append(renderer.domElement);
const camera=new THREE.PerspectiveCamera(40,1,.1,100);camera.position.set(3.4,4.5,4.8);camera.lookAt(-.4,0,0);
scene.add(new THREE.HemisphereLight(0xffffff,0x889099,2));const sun=new THREE.DirectionalLight(0xffffff,3);sun.position.set(2,6,3);sun.castShadow=true;scene.add(sun);
function box(x,y,z,w,h,d,color){const m=new THREE.Mesh(new THREE.BoxGeometry(w,h,d),new THREE.MeshStandardMaterial({color,roughness:.6}));m.position.set(x,y,z);m.castShadow=true;m.receiveShadow=true;scene.add(m);return m;}
box(-.4,-.08,0,3.6,.15,2.4,0xc7bca9);scene.add(new THREE.GridHelper(5,25,0xaab0b6,0xc4c8cc));
box(-1.6,.16,0,.4,.32,.4,0x434950);
const arm1=box(0,.45,0,1,.12,.12,0xe3a82f),arm2=box(0,.45,0,1,.1,.1,0xe3a82f),tip=box(0,.45,0,.16,.15,.18,0x343a40);
const latch=box(-.55,.15,-.45,.14,.3,.15,0xae453c);
box(-.3,.06,0,.55,.1,.48,0x81878d);const panel=box(-.3,.28,0,.48,.4,.06,0x596c7e);
const object=box(.3,.13,.45,.2,.25,.2,0x5f9069);box(.72,.025,.65,.38,.03,.38,0x98a59a);
function label(text,x,z){const c=document.createElement('canvas');c.width=512;c.height=100;const ctx=c.getContext('2d');ctx.font='36px sans-serif';ctx.fillStyle='#20252a';ctx.fillText(text,10,60);const sprite=new THREE.Sprite(new THREE.SpriteMaterial({map:new THREE.CanvasTexture(c)}));sprite.position.set(x,.85,z);sprite.scale.set(1,.2,1);scene.add(sprite);}
label('0 · Latch',-.55,-.45);label('1 · Panel',-.3,0);label('2 · Object',.3,.45);
let state=null,busy=false;
async function command(command){if(busy)return;busy=true;try{const r=await fetch('/command',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({command,initial:+document.getElementById('initial').value,budget:+document.getElementById('budget').value,strategy:document.getElementById('strategy').value,task_budget:+document.getElementById('task_budget').value})});if(!r.ok)throw Error('Simulator request failed');state=await r.json();document.getElementById('status').textContent=`${state.status} · ${state.attempts}/${state.budget} actions · ${state.probes} probes · ${state.candidates} hypotheses${state.action===null?'':` · action ${state.action}`}`;}catch(e){document.getElementById('status').textContent=e.message;}finally{busy=false;}}
for(const name of ['run','pause','reset'])document.getElementById(name).onclick=()=>command(name);
function link(mesh,a,b){mesh.position.copy(a).add(b).multiplyScalar(.5);mesh.scale.x=a.distanceTo(b);mesh.rotation.y=-Math.atan2(b.z-a.z,b.x-a.x);}
function draw(){requestAnimationFrame(draw);const v=document.getElementById('view');if(renderer.domElement.width!==v.clientWidth*renderer.getPixelRatio()||renderer.domElement.height!==v.clientHeight*renderer.getPixelRatio()){renderer.setSize(v.clientWidth,v.clientHeight);camera.aspect=v.clientWidth/v.clientHeight;camera.updateProjectionMatrix();}if(state){const x=state.tip[0]+1.6,z=state.tip[1],length=1.2;const r=Math.min(2*length-.001,Math.hypot(x,z));const a=Math.atan2(z,x),offset=Math.acos(r/(2*length));const base=new THREE.Vector3(-1.6,.45,0),elbow=new THREE.Vector3(-1.6+length*Math.cos(a+offset),.45,length*Math.sin(a+offset)),end=new THREE.Vector3(state.tip[0],.45,state.tip[1]);link(arm1,base,elbow);link(arm2,elbow,end);tip.position.copy(end);latch.rotation.z=state.state&1?Math.PI/3:0;panel.position.x=-.3+(state.state&2?.5:0);object.position.set(state.state&4?.72:.3,.13,state.state&4?.65:.45);}renderer.render(scene,camera);}
await command('reset');draw();setInterval(()=>{if(state?.running)command('tick');},50);
