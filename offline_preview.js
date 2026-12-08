"use strict";

function offlinePreview(canvas, message) {
  let gl, program, count, initialization;
  let yaw = -1., pitch = .72, distance = 76, center = [-1, -7, .3];
  const unit = v => { const n = Math.hypot(...v); return v.map(x => x / n); };
  const cross = ([a,b,c], [x,y,z]) => [b*z-c*y,c*x-a*z,a*y-b*x];
  const observer = new ResizeObserver(() => draw());
  observer.observe(canvas);

  function shader(kind, source) {
    const compiled = gl.createShader(kind);
    gl.shaderSource(compiled, source);
    gl.compileShader(compiled);
    if (!gl.getShaderParameter(compiled, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(compiled));
    return compiled;
  }

  async function initialize() {
    gl = canvas.getContext("webgl", {alpha:false});
    if (!gl) throw new Error("WebGL");
    const response = await fetch("/preview.bin");
    if (!response.ok) throw new Error("preview");
    const points = await response.arrayBuffer();
    count = points.byteLength / 16;
    program = gl.createProgram();
    gl.attachShader(program, shader(gl.VERTEX_SHADER, `
      attribute vec3 point; attribute vec4 color;
      uniform vec3 eye, right, up, ahead;
      uniform vec2 optics; varying vec3 ink;
      void main() {
        vec3 p = point - eye;
        float z = dot(p, ahead);
        gl_Position = vec4(dot(p,right)*optics.x, dot(p,up)*optics.y, z-0.27, z);
        gl_PointSize = clamp(150.0 / max(z, 0.2), 1.3, 10.0);
        ink = color.rgb;
      }`));
    gl.attachShader(program, shader(gl.FRAGMENT_SHADER, `
      precision mediump float; varying vec3 ink;
      void main() {
        if (length(gl_PointCoord - vec2(0.5)) > 0.5) discard;
        gl_FragColor = vec4(ink,1.0);
      }`));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, points, gl.STATIC_DRAW);
    const xyz = gl.getAttribLocation(program, "point"), color = gl.getAttribLocation(program, "color");
    gl.enableVertexAttribArray(xyz);
    gl.enableVertexAttribArray(color);
    gl.vertexAttribPointer(xyz, 3, gl.FLOAT, false, 16, 0);
    gl.vertexAttribPointer(color, 4, gl.UNSIGNED_BYTE, true, 16, 12);
    gl.clearColor(.075, .115, .14, 1.);
    gl.enable(gl.DEPTH_TEST);
  }

  function draw() {
    if (!program || canvas.hidden || !canvas.clientWidth) return;
    const scale = Math.min(devicePixelRatio, 2);
    const width = Math.round(canvas.clientWidth * scale), height = Math.round(canvas.clientHeight * scale);
    if (canvas.width !== width || canvas.height !== height) {
      canvas.width = width;
      canvas.height = height;
    }
    const direction = [Math.cos(pitch)*Math.cos(yaw), Math.cos(pitch)*Math.sin(yaw), Math.sin(pitch)];
    const eye = center.map((v,i) => v + distance*direction[i]);
    const ahead = direction.map(v => -v);
    const right = unit(cross(ahead, [0,0,1])), up = cross(right, ahead);
    gl.viewport(0, 0, width, height);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    for (const [name, value] of Object.entries({eye,right,up,ahead})) {
      gl.uniform3fv(gl.getUniformLocation(program, name), value);
    }
    gl.uniform2f(gl.getUniformLocation(program, "optics"), 1.8*height/width, 1.8);
    gl.drawArrays(gl.POINTS, 0, count);
  }

  return {
    async show() {
      canvas.hidden = false;
      initialization ??= initialize();
      try {
        await initialization;
        if (!canvas.hidden) message.hidden = true;
        draw();
      } catch {
        canvas.hidden = true;
        message.hidden = false;
        message.textContent = "2D 지도 사용 가능 · 3D 미리보기 연결 실패";
      }
    },
    hide() { canvas.hidden = true; },
    move(mode, x, y) {
      if (mode === "zoom") distance = Math.min(180, Math.max(.4, distance * Math.exp(y)));
      if (mode === "orbit") {
        yaw -= x * 4.5;
        pitch = Math.min(1.52, Math.max(-1.52, pitch + y * 4));
      }
      if (mode === "pan") {
        const right = [-Math.sin(yaw), Math.cos(yaw), 0];
        const up = [-Math.sin(pitch)*Math.cos(yaw), -Math.sin(pitch)*Math.sin(yaw), Math.cos(pitch)];
        center = center.map((v,i) => v + distance*(-x*right[i] + y*up[i]));
      }
      draw();
    },
    reset() { yaw = -1; pitch = .72; distance = 76; center = [-1,-7,.3]; draw(); }
  };
}
