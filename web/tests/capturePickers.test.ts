// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { mountDevicePickers, openAudio, openVideo } from '../src/capture/devices';

interface FakeDevice {
  deviceId: string;
  kind: string;
  label: string;
}

/** A stand-in for navigator.mediaDevices. */
class FakeMedia extends EventTarget {
  devices: FakeDevice[] = [];
  /** Before permission the browser blanks ids and labels. */
  permitted = true;
  defaults: Record<string, string> = {};
  failures = new Map<string, Error>();
  calls: MediaStreamConstraints[] = [];
  stopped: string[] = [];

  enumerateDevices = async (): Promise<FakeDevice[]> =>
    this.permitted ? this.devices : this.devices.map((d) => ({ kind: d.kind, deviceId: '', label: '' }));

  getUserMedia = async (constraints: MediaStreamConstraints): Promise<MediaStream> => {
    this.calls.push(constraints);
    const kind = constraints.video ? 'videoinput' : 'audioinput';
    const spec = (constraints.video || constraints.audio) as MediaTrackConstraints;
    const exact = (spec.deviceId as { exact?: string } | undefined)?.exact;
    const deviceId = exact ?? this.defaults[kind];
    const failure = this.failures.get(exact ?? `default:${kind}`);
    if (failure) throw failure;
    if (!this.devices.some((d) => d.kind === kind && d.deviceId === deviceId)) {
      const error = new Error('Requested device not found');
      error.name = exact ? 'OverconstrainedError' : 'NotFoundError';
      throw error;
    }
    this.permitted = true;
    const track = { stop: () => this.stopped.push(deviceId), getSettings: () => ({ deviceId }) };
    return { getTracks: () => [track] } as unknown as MediaStream;
  };
}

function idOf(stream: MediaStream): string | undefined {
  return stream.getTracks()[0].getSettings().deviceId;
}

function named(name: string, message = ''): Error {
  const error = new Error(message);
  error.name = name;
  return error;
}

const MAC: FakeDevice[] = [
  { deviceId: 'c-face', kind: 'videoinput', label: 'FaceTime HD Camera' },
  { deviceId: 'c-desk', kind: 'videoinput', label: 'Sam’s iPhone Desk View Camera' },
  { deviceId: 'c-phone', kind: 'videoinput', label: 'Sam’s iPhone Camera' },
  { deviceId: 'default', kind: 'audioinput', label: 'Default - MacBook Pro Microphone' },
  { deviceId: 'm-mac', kind: 'audioinput', label: 'MacBook Pro Microphone' },
  { deviceId: 'm-phone', kind: 'audioinput', label: 'Sam’s iPhone Microphone' },
  { deviceId: 'spk', kind: 'audiooutput', label: 'MacBook Pro Speakers' },
];

let media: FakeMedia;

beforeEach(() => {
  media = new FakeMedia();
  media.devices = MAC.map((d) => ({ ...d }));
  media.defaults = { videoinput: 'c-face', audioinput: 'default' };
  Object.defineProperty(navigator, 'mediaDevices', { value: media, configurable: true });
  localStorage.clear();
  document.head.innerHTML = '';
  document.body.innerHTML = '<div id="devices"></div>';
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('openAudio / openVideo', () => {
  it('asks for raw mono audio and no video', async () => {
    await openAudio('m-mac');
    expect(media.calls).toEqual([
      {
        video: false,
        audio: {
          deviceId: { exact: 'm-mac' },
          channelCount: { ideal: 1 },
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: false,
        },
      },
    ]);
  });

  it('asks for landscape 1080p video and no audio', async () => {
    await openVideo('c-face');
    expect(media.calls).toEqual([
      {
        audio: false,
        video: {
          deviceId: { exact: 'c-face' },
          width: { ideal: 1920 },
          height: { ideal: 1080 },
          aspectRatio: { ideal: 16 / 9 },
          frameRate: { ideal: 30 },
          resizeMode: { ideal: 'none' },
          backgroundBlur: { ideal: false },
        },
      },
    ]);
  });

  it('with permission already granted, opens the iPhone directly', async () => {
    expect(idOf(await openVideo())).toBe('c-phone');
    expect(idOf(await openAudio())).toBe('m-phone');
    expect(media.calls).toHaveLength(2);
    expect(media.stopped).toEqual([]);
  });

  it('before permission, opens the default, then switches to the iPhone and releases the default', async () => {
    media.permitted = false;
    expect(idOf(await openVideo())).toBe('c-phone');
    expect(media.calls).toHaveLength(2);
    expect((media.calls[0].video as MediaTrackConstraints).deviceId).toBeUndefined();
    expect(media.stopped).toEqual(['c-face']);
  });

  it('uses the default when there is no iPhone', async () => {
    media.devices = media.devices.filter((d) => !/iphone/i.test(d.label));
    media.permitted = false;
    expect(idOf(await openVideo())).toBe('c-face');
    expect(idOf(await openAudio())).toBe('default');
    expect(media.calls).toHaveLength(2);
    expect(media.stopped).toEqual([]);
  });

  it("prefers the user's remembered device over the iPhone while it is connected", async () => {
    localStorage.setItem('pmidi.device.audioinput', JSON.stringify({ deviceId: 'm-mac', label: 'MacBook Pro Microphone' }));
    expect(idOf(await openAudio())).toBe('m-mac');
    media.devices = media.devices.filter((d) => d.deviceId !== 'm-mac');
    expect(idOf(await openAudio())).toBe('m-phone');
  });

  it('falls back to the default if the preferred device will not open', async () => {
    media.failures.set('c-phone', named('NotReadableError', 'Could not start video source'));
    expect(idOf(await openVideo())).toBe('c-face');
    media.permitted = false;
    media.stopped = [];
    expect(idOf(await openVideo())).toBe('c-face');
    expect(media.stopped).toEqual([]); // the default stream was kept, not stopped
  });

  it('an explicitly requested device is never swapped for another', async () => {
    expect(idOf(await openAudio('m-mac'))).toBe('m-mac');
    media.devices = media.devices.filter((d) => d.deviceId !== 'm-mac');
    await expect(openAudio('m-mac')).rejects.toThrow('That microphone is no longer connected. Choose another one.');
  });

  it('turns permission and not-found failures into actionable messages', async () => {
    media.permitted = false;
    media.failures.set('default:videoinput', named('NotAllowedError', 'Permission denied'));
    await expect(openVideo()).rejects.toThrow(
      "Camera permission was denied. Allow it in Chrome's site settings and reload.",
    );
    media.failures.set('default:audioinput', named('NotAllowedError', 'Permission denied by system'));
    await expect(openAudio()).rejects.toThrow(/System Settings > Privacy & Security > Microphone/);
    media.failures.clear();
    media.devices = [];
    await expect(openVideo()).rejects.toThrow(/^No camera was found\./);
    await expect(openAudio()).rejects.toThrow(/^No microphone was found\./);
  });

  it('explains when the page has no access to media devices at all', async () => {
    Object.defineProperty(navigator, 'mediaDevices', { value: undefined, configurable: true });
    await expect(openVideo()).rejects.toThrow(/Open it in Chrome from http:\/\/localhost/);
  });
});

describe('mountDevicePickers', () => {
  function mount(overrides: { videoDeviceId?: string; audioDeviceId?: string } = {}) {
    const container = document.getElementById('devices') as HTMLElement;
    const onVideoChange = vi.fn<(id: string) => void>();
    const onAudioChange = vi.fn<(id: string) => void>();
    const pickers = mountDevicePickers(container, {
      videoDeviceId: 'c-phone',
      audioDeviceId: 'm-phone',
      ...overrides,
      onVideoChange,
      onAudioChange,
    });
    const select = (kind: string) =>
      container.querySelector<HTMLSelectElement>(`select[data-kind="${kind}"]`) as HTMLSelectElement;
    const labels = (kind: string) => [...select(kind).options].map((o) => o.textContent);
    const choose = (kind: string, id: string) => {
      select(kind).value = id;
      select(kind).dispatchEvent(new Event('change', { bubbles: true }));
    };
    return { container, pickers, onVideoChange, onAudioChange, select, labels, choose };
  }

  it('renders two labelled selects listing cameras and microphones', async () => {
    const { container, pickers, labels } = mount();
    await pickers.refresh();
    expect([...container.querySelectorAll('label > span')].map((s) => s.textContent)).toEqual(['Camera', 'Microphone']);
    expect(container.querySelectorAll('label > select').length).toBe(2);
    expect(labels('videoinput')).toEqual(['FaceTime HD Camera', 'Sam’s iPhone Desk View Camera', 'Sam’s iPhone Camera']);
    expect(labels('audioinput')).toEqual([
      'Default - MacBook Pro Microphone',
      'MacBook Pro Microphone',
      'Sam’s iPhone Microphone',
    ]);
  });

  it('preselects the devices in use', async () => {
    const { pickers, select } = mount({ videoDeviceId: 'c-face', audioDeviceId: 'default' });
    await pickers.refresh();
    expect(select('videoinput').value).toBe('c-face');
    expect(select('audioinput').value).toBe('default');
  });

  it('reports a user change to the right callback and remembers it', async () => {
    const { pickers, choose, onVideoChange, onAudioChange } = mount();
    await pickers.refresh();
    choose('audioinput', 'm-mac');
    expect(onAudioChange).toHaveBeenCalledExactlyOnceWith('m-mac');
    expect(onVideoChange).not.toHaveBeenCalled();
    expect(JSON.parse(localStorage.getItem('pmidi.device.audioinput') as string)).toEqual({
      deviceId: 'm-mac',
      label: 'MacBook Pro Microphone',
    });
    expect(localStorage.getItem('pmidi.device.videoinput')).toBeNull();

    choose('videoinput', 'c-face');
    expect(onVideoChange).toHaveBeenCalledExactlyOnceWith('c-face');
    expect(JSON.parse(localStorage.getItem('pmidi.device.videoinput') as string)).toEqual({
      deviceId: 'c-face',
      label: 'FaceTime HD Camera',
    });
    // The remembered choice now wins over the iPhone.
    expect(idOf(await openVideo())).toBe('c-face');
  });

  it('re-reads the list on devicechange and keeps the selection', async () => {
    const { pickers, labels, select, choose, onAudioChange } = mount();
    await pickers.refresh();
    choose('audioinput', 'm-mac');
    media.devices.push({ deviceId: 'm-usb', kind: 'audioinput', label: 'USB Microphone' });
    media.dispatchEvent(new Event('devicechange'));
    await vi.waitFor(() => expect(labels('audioinput')).toContain('USB Microphone'));
    expect(select('audioinput').value).toBe('m-mac');
    expect(onAudioChange).toHaveBeenCalledTimes(1); // refreshing is not a user change
  });

  it('says so when the device in use disappears, rather than showing another as selected', async () => {
    const { pickers, labels, select } = mount();
    await pickers.refresh();
    media.devices = media.devices.filter((d) => d.deviceId !== 'c-phone');
    await pickers.refresh();
    expect(select('videoinput').value).toBe('c-phone');
    expect(labels('videoinput')[0]).toBe('Current camera (not in the list)');
    expect(select('videoinput').options[0].disabled).toBe(true);
  });

  it('numbers devices whose labels are hidden, and handles there being none', async () => {
    const { pickers, labels, select } = mount({ videoDeviceId: undefined, audioDeviceId: undefined });
    media.devices = [
      { deviceId: 'a', kind: 'videoinput', label: '' },
      { deviceId: 'b', kind: 'videoinput', label: '' },
    ];
    await pickers.refresh();
    expect(labels('videoinput')).toEqual(['Camera 1', 'Camera 2']);
    expect(labels('audioinput')).toEqual(['No microphone found']);
    expect(select('audioinput').disabled).toBe(true);
    expect(select('videoinput').disabled).toBe(false);
  });

  it('destroy removes the controls and stops listening', async () => {
    const { container, pickers, labels } = mount();
    await pickers.refresh();
    const before = labels('audioinput');
    const remove = vi.spyOn(media, 'removeEventListener');
    pickers.destroy();
    expect(container.childElementCount).toBe(0);
    expect(remove).toHaveBeenCalledWith('devicechange', expect.any(Function));
    media.devices = [];
    media.dispatchEvent(new Event('devicechange'));
    await pickers.refresh();
    expect(before).toHaveLength(3);
  });

  it('mounting again replaces the previous controls', () => {
    const { container } = mount();
    mount();
    expect(container.querySelectorAll('select').length).toBe(2);
    expect(document.head.querySelectorAll('style').length).toBe(1);
  });
});
