// Siren built with the Web Audio API so no audio asset is required.
let ctx = null;
let timer = null;

export function startAlarm() {
  if (timer) return;
  ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
  ctx.resume?.();
  let high = false;
  const beep = () => {
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "square";
    osc.frequency.value = high ? 960 : 640;
    high = !high;
    gain.gain.value = 0.15;
    osc.connect(gain).connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.35);
  };
  beep();
  timer = setInterval(beep, 400);
}

export function stopAlarm() {
  clearInterval(timer);
  timer = null;
}

// Browsers block audio until the user interacts with the page once.
export function unlockAudio() {
  ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
  ctx.resume?.();
}
