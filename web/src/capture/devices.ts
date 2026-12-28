/**
 * Camera and microphone selection.
 *
 * Owned by the feat/capture branch. The exported names and signatures below
 * are the contract with main.ts.
 *
 * The intended source is an iPhone through Continuity Camera, which macOS
 * lists as an ordinary camera and microphone. With no device named, the
 * order of preference is: the device the user last picked in the pickers (if
 * it is connected), then a device whose label mentions "iPhone", then the
 * system default. The choosing itself lives in deviceLogic.ts.
 */

import { homographyFromQuad, project, type Calibration, type Pt } from '../keyboard/homography';
import {
  choosePreferredDevice,
  describeMediaError,
  deviceNoun,
  devicesOfKind,
  labelsAvailable,
  loadChoice,
  saveChoice,
  type ChoiceStore,
  type DeviceKind,
} from './deviceLogic';

export interface DevicePickers {
  /** Re-read the device list (labels appear only after permission). */
  refresh(): Promise<void>;
  destroy(): void;
}

export interface DevicePickerOptions {
  /** Device ids currently in use, to preselect. */
  videoDeviceId?: string;
  audioDeviceId?: string;
  onVideoChange(deviceId: string): void;
  onAudioChange(deviceId: string): void;
}

function store(): ChoiceStore | undefined {
  try {
    return window.localStorage;
  } catch {
    return undefined; // storage disabled
  }
}

function mediaDevices(): MediaDevices {
  const devices = globalThis.navigator?.mediaDevices;
  if (!devices?.getUserMedia) {
    throw new Error(
      'This page cannot reach the camera or microphone here. Open it in Chrome from http://localhost.',
    );
  }
  return devices;
}

function constraints(kind: DeviceKind, deviceId: string | undefined): MediaStreamConstraints {
  const device = deviceId ? { deviceId: { exact: deviceId } } : {};
  if (kind === 'videoinput') {
    // Prefer a native mode over a crop, and match the recorder's cadence.
    // These are all preferences so 29.97 fps and lower-spec cameras work too.
    const video = {
      ...device,
      width: { ideal: 1920 },
      height: { ideal: 1080 },
      aspectRatio: { ideal: 16 / 9 },
      frameRate: { ideal: 30 },
      resizeMode: { ideal: 'none' },
      backgroundBlur: { ideal: false },
    };
    return { audio: false, video };
  }
  return {
    video: false,
    audio: {
      ...device,
      channelCount: { ideal: 1 },
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: false,
    },
  };
}

async function request(kind: DeviceKind, deviceId?: string): Promise<MediaStream> {
  try {
    return await mediaDevices().getUserMedia(constraints(kind, deviceId));
  } catch (error) {
    throw describeMediaError(kind, error, deviceId !== undefined);
  }
}

function stopStream(stream: MediaStream): void {
  stream.getTracks().forEach((track) => track.stop());
}

async function open(kind: DeviceKind, deviceId: string | undefined): Promise<MediaStream> {
  if (deviceId) return request(kind, deviceId);

  const media = mediaDevices();
  const saved = loadChoice(kind, store());
  const before = await media.enumerateDevices().catch(() => []);

  if (labelsAvailable(before, kind)) {
    // Permission was granted earlier, so we can go straight to the right one.
    const preferred = choosePreferredDevice(before, kind, saved);
    if (preferred) {
      try {
        return await request(kind, preferred);
      } catch {
        // It went away, or is busy. Fall back to the default below.
      }
    }
    return request(kind);
  }

  // No labels yet: open the default (this is what asks for permission), then
  // look at the list again and switch if something better is there.
  const first = await request(kind);
  const after = await media.enumerateDevices().catch(() => []);
  const preferred = choosePreferredDevice(after, kind, saved);
  const current = first.getTracks()[0]?.getSettings().deviceId;
  if (!preferred || preferred === current) return first;
  try {
    const better = await request(kind, preferred);
    stopStream(first);
    return better;
  } catch {
    return first;
  }
}

/**
 * Open the camera. With no id, prefer an iPhone, else the default camera.
 * Prefer native 1920x1080 at 30 fps but accept what the device gives.
 */
export async function openVideo(deviceId?: string): Promise<MediaStream> {
  return open('videoinput', deviceId);
}

/** Ask autofocus to meter the middle keys once per calibration, never per frame. */
export async function focusKeyboard(stream: MediaStream, calibration: Calibration): Promise<void> {
  const track = stream.getVideoTracks()[0];
  if (!track || track.readyState !== 'live') return;
  try {
    // Image Capture extensions aren't in every browser or lib.dom version.
    const supported = mediaDevices().getSupportedConstraints() as MediaTrackSupportedConstraints & {
      pointsOfInterest?: boolean;
    };
    if (!supported.pointsOfInterest) return;
    const capabilities = track.getCapabilities() as MediaTrackCapabilities & { focusMode?: string[] };
    if (!capabilities.focusMode?.includes('continuous')) return;

    const { quad, videoWidth, videoHeight } = calibration;
    const center = project(homographyFromQuad(quad), 0.5, 0.5);
    const x = center.x / videoWidth;
    const y = center.y / videoHeight;
    if (!(x >= 0 && x <= 1 && y >= 0 && y <= 1)) return;

    // Preserve the selected format. Chrome rejects mixing camera controls and
    // video dimensions in one constraint set, so keep focus in its own set.
    const constraints = track.getConstraints();
    const focus: MediaTrackConstraintSet & { focusMode: string; pointsOfInterest: Pt[] } = {
      focusMode: 'continuous',
      pointsOfInterest: [{ x, y }],
    };
    await track.applyConstraints({ ...constraints, advanced: [focus] });
  } catch {
    // Some drivers advertise controls they reject. Keep the working stream.
  }
}

/**
 * Open the microphone as raw as the browser allows: mono, with echo
 * cancellation, noise suppression and automatic gain control all off.
 * With no id, prefer an iPhone, else the default microphone.
 */
export async function openAudio(deviceId?: string): Promise<MediaStream> {
  return open('audioinput', deviceId);
}

const STYLE_ID = 'pmidi-device-pickers-style';
const STYLE = `
.pmidi-pickers {
  display: grid;
  grid-template-columns: auto minmax(0, 1fr);
  gap: 6px 8px;
  align-items: center;
}
.pmidi-pickers label { display: contents; }
.pmidi-pickers span { font-size: 12px; opacity: 0.75; white-space: nowrap; }
.pmidi-pickers select {
  font: inherit;
  color: #fff;
  background: rgba(255, 255, 255, 0.12);
  border: 1px solid rgba(255, 255, 255, 0.3);
  border-radius: 6px;
  padding: 4px 6px;
  width: 100%;
  min-width: 0;
  text-overflow: ellipsis;
}
.pmidi-pickers option { color: #fff; background: #222; }
`;

function ensureStyle(doc: Document): void {
  if (doc.getElementById(STYLE_ID)) return;
  const style = doc.createElement('style');
  style.id = STYLE_ID;
  style.textContent = STYLE;
  doc.head.appendChild(style);
}

interface Picker {
  kind: DeviceKind;
  select: HTMLSelectElement;
  /** Device id in use, as far as we know. */
  selected: string | undefined;
}

/** Render camera and microphone <select> controls into `container`. */
export function mountDevicePickers(
  container: HTMLElement,
  options: DevicePickerOptions,
): DevicePickers {
  const doc = container.ownerDocument;
  ensureStyle(doc);

  const root = doc.createElement('div');
  root.className = 'pmidi-pickers';

  function build(kind: DeviceKind, title: string, selected: string | undefined): Picker {
    const label = doc.createElement('label');
    const caption = doc.createElement('span');
    caption.textContent = title;
    const select = doc.createElement('select');
    select.dataset.kind = kind;
    select.disabled = true;
    label.append(caption, select);
    root.appendChild(label);
    return { kind, select, selected };
  }

  const pickers: Picker[] = [
    build('videoinput', 'Camera', options.videoDeviceId),
    build('audioinput', 'Microphone', options.audioDeviceId),
  ];

  function fill(picker: Picker, devices: readonly MediaDeviceInfo[]): void {
    const { select, kind } = picker;
    const list = devicesOfKind(devices, kind);
    const noun = deviceNoun(kind);
    const entries = list.map((device, index) => {
      const option = doc.createElement('option');
      option.value = device.deviceId;
      option.textContent = device.label || `${noun[0].toUpperCase()}${noun.slice(1)} ${index + 1}`;
      option.dataset.label = device.label;
      return option;
    });
    if (picker.selected !== undefined && !list.some((d) => d.deviceId === picker.selected)) {
      // The device in use has gone, or cannot be listed. Say so instead of
      // silently showing some other device as selected.
      const missing = doc.createElement('option');
      missing.value = picker.selected;
      missing.textContent = `Current ${noun} (not in the list)`;
      missing.disabled = true;
      entries.unshift(missing);
    }
    if (entries.length === 0) {
      const none = doc.createElement('option');
      none.value = '';
      none.textContent = `No ${noun} found`;
      none.disabled = true;
      entries.push(none);
    }
    select.replaceChildren(...entries);
    if (picker.selected !== undefined) select.value = picker.selected;
    select.disabled = list.length === 0;
  }

  for (const picker of pickers) {
    picker.select.addEventListener('change', () => {
      const deviceId = picker.select.value;
      if (deviceId === '') return;
      picker.selected = deviceId;
      const label = picker.select.selectedOptions[0]?.dataset.label ?? '';
      saveChoice(picker.kind, { deviceId, label }, store());
      if (picker.kind === 'videoinput') options.onVideoChange(deviceId);
      else options.onAudioChange(deviceId);
    });
    fill(picker, []);
  }

  let destroyed = false;
  let latest = 0;

  async function refresh(): Promise<void> {
    const ticket = ++latest;
    let devices: MediaDeviceInfo[];
    try {
      devices = await mediaDevices().enumerateDevices();
    } catch {
      devices = [];
    }
    if (destroyed || ticket !== latest) return;
    for (const picker of pickers) fill(picker, devices);
  }

  const onDeviceChange = (): void => void refresh();
  const media = globalThis.navigator?.mediaDevices;
  media?.addEventListener?.('devicechange', onDeviceChange);

  container.replaceChildren(root);

  return {
    refresh,
    destroy() {
      destroyed = true;
      media?.removeEventListener?.('devicechange', onDeviceChange);
      root.remove();
    },
  };
}
