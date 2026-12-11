(() => {
  "use strict";

  const field = document.querySelector(".field");
  const toggle = document.querySelector(".shader");
  const touchRegion = document.querySelector(".hero");
  const touchHint = document.querySelector("#mobile-flow-tip");
  const canvas = document.querySelector("#shader");
  const preference = matchMedia("(prefers-reduced-motion: reduce)");
  const coarse = matchMedia("(pointer: coarse)");
  const compatible = document.documentElement.hasAttribute("data-cad-compat");
  let attempted = false;
  const points = [];
  const MAX_SPLATS = 6;
  let previous = null;
  let touchId = null;
  let litCard = null;
  const motionKey = "cad-vault:shader-motion";
  let choice = null;
  try { choice = localStorage.getItem(motionKey); } catch {}
  let enabled = choice === null ? !preference.matches : choice === "on";
  let renderer = null;
  let fallback = null;
  let raf = 0;
  let last = 0;
  let time = 0;
  let scroll = 0;
  let heat = 0;

  // Splat, advection and pressure passes adapted from Pavel Dobryakov's MIT
  // https://github.com/PavelDoGreat/WebGL-Fluid-Simulation
  // License: PavelDobryakov-MIT.txt
  function fluid() {
    const gl = canvas.getContext("webgl2", {
      alpha: false, antialias: false, depth: false, stencil: false, powerPreference: "low-power"
    });
    if (!gl || !gl.getExtension("EXT_color_buffer_float")) return null;
    const linear = Boolean(gl.getExtension("OES_texture_float_linear"));
    const vertex = `#version 300 es
      out vec2 uv;
      void main() {
        vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2));
        uv = p;
        gl_Position = vec4(p*2.0-1.0,0.0,1.0);
      }
    `;
    const preamble = `#version 300 es
      precision highp float;
      precision highp sampler2D;
      in vec2 uv;
      out vec4 pixel;
      uniform sampler2D a, b;
      uniform vec2 cell;
      #define L (uv-vec2(cell.x,0.0))
      #define R (uv+vec2(cell.x,0.0))
      #define B (uv-vec2(0.0,cell.y))
      #define T (uv+vec2(0.0,cell.y))
    `;
    const sample = linear
      ? "vec4 smoothSample(sampler2D tex, vec2 p) { return texture(tex,p); }"
      : `
        vec4 smoothSample(sampler2D tex, vec2 p) {
          vec2 size = vec2(textureSize(tex,0)), pos = p*size-.5;
          vec2 f = fract(pos), q = (floor(pos)+.5)/size, d = 1.0/size;
          return mix(mix(texture(tex,q),texture(tex,q+vec2(d.x,0)),f.x),
            mix(texture(tex,q+vec2(0,d.y)),texture(tex,q+d),f.x),f.y);
        }
      `;
    function shader(type, text) {
      const result = gl.createShader(type);
      gl.shaderSource(result, text);
      gl.compileShader(result);
      if (!gl.getShaderParameter(result, gl.COMPILE_STATUS)) {
        const reason = gl.getShaderInfoLog(result);
        gl.deleteShader(result);
        throw new Error(reason);
      }
      return result;
    }
    const quad = shader(gl.VERTEX_SHADER, vertex);
    function program(fragment) {
      const stage = shader(gl.FRAGMENT_SHADER, preamble + sample + fragment);
      const result = gl.createProgram();
      gl.attachShader(result, quad);
      gl.attachShader(result, stage);
      gl.linkProgram(result);
      gl.deleteShader(stage);
      if (!gl.getProgramParameter(result, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(result));
      const uniforms = {};
      for (let i = 0; i < gl.getProgramParameter(result, gl.ACTIVE_UNIFORMS); i++) {
        const uniform = gl.getActiveUniform(result,i).name;
        uniforms[uniform.replace("[0]","")] = gl.getUniformLocation(result,uniform);
      }
      return { id:result, u:uniforms };
    }

    const transport = program(`
      uniform float dt, clock, aspect, isDye;
      uniform int count;
      uniform vec4 stamps[6], impulses[6];
      void main() {
        vec2 r = uv*vec2(aspect,1.0);
        vec2 speed = smoothSample(a,uv).xy;
        vec2 breeze = vec2(7.0*sin(r.y*7.0+clock*.65)+10.0, 8.0*cos(r.x*5.0+clock*.54));
        vec4 payload = smoothSample(b,uv-dt*(speed+breeze)*cell);
        payload /= 1.0 + dt*mix(.8,1.45,isDye);
        for (int i=0; i<6; ++i) {
          if (i>=count) break;
          vec2 p = (uv-stamps[i].xy)*vec2(aspect,1.0);
          float radius = stamps[i].z;
          float amount = stamps[i].w;
          vec4 impulse = impulses[i];
          float splat = exp(-dot(p,p)/radius);
          if (isDye>.5) {
            payload.xy += impulse.zw * amount * splat;
          } else {
            vec2 rotation = vec2(-p.y,p.x)*sqrt(1.0/radius);
            payload.xy += (impulse.xy+rotation*24.0*amount)*splat;
          }
        }
        pixel = vec4(clamp(payload.xy,vec2(-180.0),vec2(mix(180.0,5.0,isDye))),0,1);
      }
    `);
    const derivatives = program(`
      void main() {
        vec2 c=texture(a,uv).xy, l=texture(a,L).xy, r=texture(a,R).xy;
        vec2 t=texture(a,T).xy, g=texture(a,B).xy;
        float divergence=.5*((R.x>1.0?-c.x:r.x)-(L.x<0.0?-c.x:l.x)
          +(T.y>1.0?-c.y:t.y)-(B.y<0.0?-c.y:g.y));
        pixel=vec4(.5*(r.y-l.y-t.x+g.x), divergence,0,1);
      }
    `);
    const curl = program(`
      uniform float dt;
      void main() {
        vec2 force=.5*vec2(abs(texture(b,T).x)-abs(texture(b,B).x),
                           abs(texture(b,R).x)-abs(texture(b,L).x));
        force *= 29.0 * texture(b,uv).x / (length(force)+.0001);
        force.y *= -1.0;
        pixel = vec4(clamp(texture(a,uv).xy+dt*force,-180.0,180.0),0,1);
      }
    `);
    const jacobi = program(`
      uniform float relax;
      void main() {
        float neighbors = texture(a,L).x+texture(a,R).x+texture(a,T).x+texture(a,B).x;
        pixel=vec4((neighbors*relax-texture(b,uv).y)*.25,0,0,1);
      }
    `);
    const gradient = program(`
      void main() {
        vec2 slope=vec2(texture(b,R).x-texture(b,L).x,texture(b,T).x-texture(b,B).x);
        pixel=vec4(texture(a,uv).xy-slope,0,1);
      }
    `);
    const display = program(`
      uniform float clock, aspect, scroll;
      uniform vec2 resolution;
      float hash(vec2 p) {
        vec3 q=fract(vec3(p.xyx)*.1031);
        q+=dot(q,q.yzx+33.33);
        return fract((q.x+q.y)*q.z);
      }
      float noise(vec2 p) {
        vec2 i=floor(p), f=fract(p);
        f=f*f*(3.0-2.0*f);
        return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.0),f.x),f.y);
      }
      float stream(vec2 p, float t, float direction) {
        float wave = p.y + .15*sin(p.x*4.3 + direction*t) + .065*sin(p.x*10.0-t*1.26);
        float detail = noise(vec2(p.x*4.9-direction*t*.82,wave*6.4+t*.28));
        wave += .23*(detail-.5);
        float spine=exp(-abs(wave)*11.0), skirt=exp(-abs(wave)*4.0);
        float threads=pow(.5+.5*sin(wave*61.0+detail*10.0+t*direction*1.7),7.0);
        return (skirt*.24 + spine*(.21+.82*threads))*(.60+.40*detail);
      }
      void main() {
        vec2 wake=clamp(smoothSample(b,uv).xy,-130.0,130.0)*cell*.071;
        vec2 p=(uv-wake-.5)*vec2(aspect,1.0);
        float t=clock*.89;
        float bank=.16*sin(scroll*.88);
        float warm=stream(vec2(p.x, p.y-.253-p.x*.37+bank),t,1.0);
        float cold=stream(vec2(-p.x,p.y-.12+p.x*.33-bank),t+.8,-1.0);
        float lower=stream(vec2(p.x,p.y+.28-p.x*.12-bank),t+2.2,-1.0);
        warm *= .35+.65*(1.0-smoothstep(.28,.86,uv.x));
        cold *= .38+.62*smoothstep(.22,.90,uv.x);
        float haze=noise(p*3.3+vec2(t*.37, -t*.21));
        vec2 dye=max(vec2(0), smoothSample(a,uv).xy);
        vec2 depth=clamp(1.0-exp(-dye*.98),0.0,1.0);
        vec2 light=clamp(1.0-exp(-dye*1.67),0.0,1.0);
        vec3 ember=vec3(1.0,.26,.073), ice=vec3(.036,.68,1.0);
        vec3 color=vec3(.016,.021,.040);
        color+=ember*(warm*.61 + haze*.028);
        color+=ice*(cold*.67 + lower*.22 + (1.0-haze)*.035);
        color+=ember*(depth.x*.36 + pow(light.x,3.8)*.41);
        color+=ice*(depth.y*.37 + pow(light.y,3.8)*.40);
        float rim=length(depth-smoothSample(a,uv+vec2(.004,-.004)).xy/(1.0+smoothSample(a,uv+vec2(.004,-.004)).xy));
        color+=vec3(.15,.24,.27)*min(rim,.33);
        vec2 grid=abs(fract(gl_FragCoord.xy/max(resolution.y*.081,1.0)+.5)-.5);
        color+=vec3(.035,.045,.055)*(1.0-smoothstep(.004,.023,min(grid.x,grid.y)));
        color*=.90+.1*(1.0-smoothstep(.18,.88,length(uv-.5)));
        pixel=vec4(min(color,vec3(.83,.79,.85)),1.0);
      }
    `);
    gl.deleteShader(quad);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(gl.createVertexArray());

    let width=0, height=0, aspect=1;
    let velocity, dye, pressure, derivativesBuffer, targets=[];
    let frameCell=[1,1];
    const stampData=new Float32Array(MAX_SPLATS*4);
    const impulseData=new Float32Array(MAX_SPLATS*4);

    function target(w,h) {
      const texture=gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D,texture);
      const filter=linear?gl.LINEAR:gl.NEAREST;
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,filter);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MAG_FILTER,filter);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
      gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA16F,w,h,0,gl.RGBA,gl.HALF_FLOAT,null);
      const fbo=gl.createFramebuffer();
      gl.bindFramebuffer(gl.FRAMEBUFFER,fbo);
      gl.framebufferTexture2D(gl.FRAMEBUFFER,gl.COLOR_ATTACHMENT0,gl.TEXTURE_2D,texture,0);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER)!==gl.FRAMEBUFFER_COMPLETE) throw new Error("Fluid framebuffer is unavailable");
      gl.clearColor(0,0,0,0);
      gl.clear(gl.COLOR_BUFFER_BIT);
      const result={texture,fbo,w,h};
      targets.push(result);
      return result;
    }

    function resize() {
      const rect=field.getBoundingClientRect();
      const scale=Math.min(coarse.matches ? .79 : .92,1080/rect.width,720/rect.height);
      width=Math.max(1,Math.round(rect.width*scale));
      height=Math.max(1,Math.round(rect.height*scale));
      if (canvas.width===width && canvas.height===height && velocity) return;
      canvas.width=width;
      canvas.height=height;
      aspect=width/height;
      for (const old of targets) {
        gl.deleteTexture(old.texture);
        gl.deleteFramebuffer(old.fbo);
      }
      targets=[];
      const short=coarse.matches?69:100;
      const w=Math.max(4,Math.round(short*Math.max(1,aspect)));
      const h=Math.max(4,Math.round(short*Math.max(1,1/aspect)));
      frameCell=[1/w,1/h];
      velocity=[target(w,h),target(w,h)];
      pressure=[target(w,h),target(w,h)];
      derivativesBuffer=target(w,h);
      dye=[target(Math.round(w*1.48),Math.round(h*1.48)),target(Math.round(w*1.48),Math.round(h*1.48))];
    }

    function prepare(pass, into, a, b) {
      gl.useProgram(pass.id);
      gl.bindFramebuffer(gl.FRAMEBUFFER,into ? into.fbo : null);
      gl.viewport(0,0,into ? into.w : width,into ? into.h : height);
      const u=pass.u;
      gl.uniform2fv(u.cell,frameCell);
      if (a) {
        gl.activeTexture(gl.TEXTURE0);
        gl.bindTexture(gl.TEXTURE_2D,a.texture);
        gl.uniform1i(u.a,0);
      }
      if (b) {
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D,b.texture);
        gl.uniform1i(u.b,1);
      }
      return u;
    }
    function run(pass, into, a, b) {
      prepare(pass,into,a,b);
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
    function advect(buffers, flow, dt, clock, count, isDye) {
      const u=prepare(transport,buffers[1],flow,buffers[0]);
      gl.uniform1f(u.dt,dt);
      gl.uniform1f(u.clock,clock);
      gl.uniform1f(u.aspect,aspect);
      gl.uniform1f(u.isDye,isDye);
      gl.uniform1i(u.count,count);
      gl.uniform4fv(u.stamps,stampData);
      gl.uniform4fv(u.impulses,impulseData);
      gl.drawArrays(gl.TRIANGLES,0,3);
      buffers.reverse();
    }
    function draw(dt, now, offset, marks) {
      resize();
      if (dt>0) {
        for(let i=0;i<marks.length;i++) {
          const {x,y,dx,dy,amount,color}=marks[i];
          stampData.set([x,y,coarse.matches ? .0034 : .0018,amount],i*4);
          impulseData.set([dx*1900,dy*1900,1.27*(1-color),1.31*color],i*4);
        }
        advect(velocity,velocity[0],dt,now,marks.length,0);
        run(derivatives,derivativesBuffer,velocity[0]);
        const u=prepare(curl,velocity[1],velocity[0],derivativesBuffer);
        gl.uniform1f(u.dt,dt);
        gl.drawArrays(gl.TRIANGLES,0,3);
        velocity.reverse();
        for(let i=0;i<5;i++) {
          const pressureUniforms=prepare(jacobi,pressure[1],pressure[0],derivativesBuffer);
          gl.uniform1f(pressureUniforms.relax,i===0 ? .72 : 1);
          gl.drawArrays(gl.TRIANGLES,0,3);
          pressure.reverse();
        }
        run(gradient,velocity[1],velocity[0],pressure[0]);
        velocity.reverse();
        advect(dye,velocity[0],dt,now,marks.length,1);
      }
      const u=prepare(display,null,dye[0],velocity[0]);
      gl.uniform1f(u.clock,now);
      gl.uniform1f(u.aspect,aspect);
      gl.uniform1f(u.scroll,offset);
      gl.uniform2f(u.resolution,width,height);
      gl.drawArrays(gl.TRIANGLES,0,3);
    }
    function clear() {
      gl.clearColor(0,0,0,0);
      for (const item of targets) {
        gl.bindFramebuffer(gl.FRAMEBUFFER,item.fbo);
        gl.clear(gl.COLOR_BUFFER_BIT);
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER,null);
    }
    return {draw,clear};
  }

  function fallbackWake() {
    const layer = document.createElement("canvas");
    layer.className = "field-wake";
    field.append(layer);
    const ink = layer.getContext("2d");
    if (!ink) return null;
    let wake = [];
    return {
      clear() {
        wake = [];
        ink.clearRect(0, 0, layer.width, layer.height);
      },
      draw(dt, clock, marks) {
        const w = Math.round(field.clientWidth*.65), h = Math.round(field.clientHeight*.65);
        if (layer.width!==w || layer.height!==h) {
          layer.width=w;
          layer.height=h;
          wake=[];
        }
        for (const mark of marks) wake.push({...mark,age:0});
        ink.clearRect(0,0,w,h);
        ink.lineCap="round";
        ink.globalCompositeOperation="lighter";
        for (const p of wake) {
          p.age += dt;
          const fade = Math.max(0,1-p.age/1.55);
          const bend = Math.sin(clock*2+p.y*17)*p.age;
          const x=(p.x+p.dx*p.age*2.8+bend*.023)*w;
          const y=(1-p.y-p.dy*p.age*2.8-.035*p.age)*h;
          const endX=x-p.dx*w*1.7+18*bend;
          const endY=y+p.dy*h*1.7+22*bend;
          const rgb=p.color>.55?"22,205,255":"255,85,33";
          const color=ink.createLinearGradient(endX,endY,x,y);
          color.addColorStop(0,"transparent");
          color.addColorStop(1,"rgba("+rgb+","+fade*.30+")");
          ink.strokeStyle=color;
          ink.lineWidth=(4+22*p.amount)*(1+p.age*.55);
          ink.shadowColor="rgba("+rgb+","+fade*.55+")";
          ink.shadowBlur=13;
          ink.beginPath();
          ink.moveTo(endX,endY);
          ink.quadraticCurveTo(x, endY+9*bend, x, y);
          ink.stroke();
        }
        wake=wake.filter(p=>p.age<1.55);
      }
    };
  }

  function prepareRenderer() {
    attempted=true;
    if (!compatible) {
      try { renderer=fluid(); } catch (error) {
        console.info("CAD VAULT uses its lightweight motion layer.",error.message);
        renderer=null;
      }
    }
    if (!renderer && !fallback) fallback=fallbackWake();
  }
  function clearCard() {
    previous=null;
    touchId=null;
    if (litCard) litCard.style.removeProperty("--shine");
    litCard=null;
  }
  function stop() {
    cancelAnimationFrame(raf);
    raf=0;
    last=0;
  }
  function sync() {
    stop();
    if (enabled && !document.hidden && !attempted) prepareRenderer();
    field.dataset.mode = !enabled ? (choice===null && preference.matches?"static":"off")
      : renderer?"webgl":"fallback";
    field.dataset.paused=String(document.hidden);
    toggle.setAttribute("aria-pressed",String(enabled));
    const isStatic=field.dataset.mode==="static";
    toggle.textContent=coarse.matches
      ? (enabled?(compatible?"动效：轻量":"动效：开启"):isStatic?"动效：静态":"动效：关闭")
      : (enabled?"SHADER: ON":isStatic?"SHADER: 静态":"SHADER: OFF");
    touchHint.textContent=enabled?"在标题区横向划动，看光流跟手。":"轻点右上角按钮即可开启光效。";
    toggle.title=field.dataset.mode==="static"?"系统已启用减少动态，点击可开启本站光流":enabled&&!renderer?"当前使用轻量流动背景":"";
    if (enabled && !document.hidden) raf=requestAnimationFrame(tick);
    else {
      clearCard();
      points.length=0;
      if (fallback) fallback.clear();
      if (!enabled && renderer) renderer.clear();
    }
  }
  function tick(now) {
    raf=0;
    if (!enabled || document.hidden) return;
    const elapsed=last?now-last:17;
    if (elapsed >= (coarse.matches?31:15) || !last) {
      const dt=Math.min(.045,elapsed/1000);
      last=now;
      time+=dt;
      scroll+=(window.scrollY/780-scroll)*Math.min(1,dt*6);
      heat=Math.max(0,heat-dt*.48);
      if (litCard) litCard.style.setProperty("--shine",String(heat));
      const marks=points.splice(0,MAX_SPLATS);
      try {
        if (renderer) renderer.draw(dt,time,scroll,marks);
        else if (fallback) fallback.draw(dt,time,marks);
      } catch (error) {
        console.info("CAD VAULT uses its lightweight motion layer.",error.message);
        renderer=null;
        if (!fallback) fallback=fallbackWake();
        sync();
        return;
      }
    }
    raf=requestAnimationFrame(tick);
  }

  function input(event) {
    if (!enabled || document.hidden || !(event.target instanceof Element)) return;
    const touch=event.pointerType==="touch";
    if (touch && event.type==="pointermove" && event.pointerId!==touchId) return;
    const bounds=field.getBoundingClientRect();
    const x=Math.min(1,Math.max(0,(event.clientX-bounds.left)/bounds.width));
    const y=Math.min(1,Math.max(0,1-(event.clientY-bounds.top)/bounds.height));
    const start=previous || {x,y};
    const dx=x-start.x, dy=y-start.y;
    const distance=Math.hypot(dx*bounds.width,dy*bounds.height);
    if (!previous || distance>3 || event.type==="pointerdown") {
      const count=Math.min(4,Math.max(1,Math.ceil(distance/45)));
      const amount=Math.min(.95,.34+distance/145);
      for(let i=1;i<=count;i++) {
        const toX=start.x+dx*i/count;
        points.push({
          x:toX,y:start.y+dy*i/count,dx:Math.max(-.049,Math.min(.049,dx/count)),
          dy:Math.max(-.049,Math.min(.049,dy/count)),amount,
          color:Math.max(.06,Math.min(.98,(toX-.24)*1.86))
        });
      }
      if (points.length>MAX_SPLATS) points.splice(0,points.length-MAX_SPLATS);
      previous={x,y};
    }
    const next=event.target.closest(".work-card, .focus-detail");
    if (litCard && next!==litCard) litCard.style.removeProperty("--shine");
    litCard=next;
    heat=1;
    if (litCard) {
      const box=litCard.getBoundingClientRect();
      litCard.style.setProperty("--card-x",event.clientX-box.left+"px");
      litCard.style.setProperty("--card-y",event.clientY-box.top+"px");
      litCard.style.setProperty("--shine","1");
    }
    if (touch && touchId!==event.pointerId) previous=null;
  }

  function beginTouch(event) {
    if (event.pointerType!=="touch" || !event.isPrimary || !enabled || !(event.target instanceof Element)) return;
    previous=null;
    if (touchRegion.contains(event.target) && !event.target.closest("a,button,input,textarea,select")) {
      touchId=event.pointerId;
    }
    input(event);
  }
  function finishTouch(event) {
    if (touchId!==event.pointerId) return;
    touchId=null;
    previous=null;
  }

  toggle.disabled=false;
  toggle.addEventListener("click",() => {
    enabled=!enabled;
    choice=enabled?"on":"off";
    try { localStorage.setItem(motionKey,choice); } catch {}
    sync();
  });
  function updatePreference() {
    choice=null;
    enabled=!preference.matches;
    try { localStorage.removeItem(motionKey); } catch {}
    sync();
  }
  function watchMedia(query, handler) {
    if (query.addEventListener) query.addEventListener("change",handler);
    else if (query.addListener) query.addListener(handler);
  }
  watchMedia(preference,updatePreference);
  document.addEventListener("visibilitychange",sync);
  addEventListener("pagehide",stop);
  addEventListener("pageshow",sync);
  addEventListener("pointermove",input,{passive:true});
  addEventListener("pointerdown",beginTouch,{passive:true});
  addEventListener("pointerup",finishTouch,{passive:true});
  addEventListener("pointercancel",finishTouch,{passive:true});
  watchMedia(coarse,sync);
  document.documentElement.addEventListener("pointerleave",clearCard);
  canvas.addEventListener("webglcontextlost",event=>{
    event.preventDefault();
    renderer=null;
    if (!fallback) fallback=fallbackWake();
    sync();
  });
  canvas.addEventListener("webglcontextrestored",() => {
    attempted=false;
    sync();
  });
  sync();
})();
