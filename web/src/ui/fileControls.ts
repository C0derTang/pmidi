function clock(seconds: number): string {
  const whole = Math.floor(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, '0')}`;
}

/** File-only transport. Submit a seek on release, not on every scrub pixel. */
export function mountFileControls(video: HTMLVideoElement, seek: (seconds: number) => void) {
  const controls = document.querySelector<HTMLFieldSetElement>('#playback')!;
  const position = controls.querySelector<HTMLInputElement>('#position')!;
  const time = controls.querySelector<HTMLOutputElement>('output')!;
  const restart = controls.querySelector<HTMLButtonElement>('#restart')!;
  const back = controls.querySelector<HTMLButtonElement>('#rewind')!;
  let scrubbing = false;
  let loading = true;
  let recording = false;

  function update() {
    if (controls.hidden || !Number.isFinite(video.duration)) return;
    position.max = String(video.duration);
    if (!scrubbing) position.value = String(video.currentTime);
    time.textContent = clock(scrubbing ? position.valueAsNumber : video.currentTime) + ' / ' + clock(video.duration);
    restart.textContent = video.ended ? 'Replay' : 'Restart';
  }

  function lock() {
    controls.disabled = loading || recording;
    controls.title = recording ? 'Stop recording to change position' : '';
    if (controls.disabled) scrubbing = false;
    update();
  }

  restart.addEventListener('click', () => seek(0));
  back.addEventListener('click', () => seek(Math.max(0, video.currentTime - 10)));
  position.addEventListener('input', () => { scrubbing = true; update(); });
  position.addEventListener('change', () => {
    scrubbing = false;
    seek(Math.min(position.valueAsNumber, Math.max(0, video.duration - 0.1)));
  });
  position.addEventListener('pointercancel', () => { scrubbing = false; update(); });
  for (const event of ['timeupdate', 'durationchange', 'ended', 'play']) video.addEventListener(event, update);

  return {
    loading(value: boolean) {
      controls.hidden = false;
      loading = value;
      lock();
    },
    recording(value: boolean) {
      recording = value;
      lock();
    },
  };
}
