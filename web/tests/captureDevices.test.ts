import { describe, expect, it } from 'vitest';
import {
  choosePreferredDevice,
  describeMediaError,
  devicesOfKind,
  labelsAvailable,
  loadChoice,
  saveChoice,
  type ChoiceStore,
  type DeviceEntry,
} from '../src/capture/deviceLogic';

function cam(deviceId: string, label: string): DeviceEntry {
  return { deviceId, label, kind: 'videoinput' };
}
function mic(deviceId: string, label: string): DeviceEntry {
  return { deviceId, label, kind: 'audioinput' };
}

const MAC = [
  cam('c-face', 'FaceTime HD Camera (3A71F:Built-in)'),
  cam('c-desk', 'Sam’s iPhone Desk View Camera'),
  cam('c-phone', 'Sam’s iPhone Camera'),
  mic('default', 'Default - MacBook Pro Microphone (Built-in)'),
  mic('m-mac', 'MacBook Pro Microphone (Built-in)'),
  mic('m-phone', 'Sam’s iPhone Microphone'),
  { deviceId: 'spk', label: 'MacBook Pro Speakers', kind: 'audiooutput' },
];

function memoryStore(initial: Record<string, string> = {}): ChoiceStore & { data: Record<string, string> } {
  const data = { ...initial };
  return {
    data,
    getItem: (key) => (key in data ? data[key] : null),
    setItem: (key, value) => {
      data[key] = value;
    },
  };
}

describe('choosePreferredDevice', () => {
  it('prefers the iPhone camera and microphone', () => {
    expect(choosePreferredDevice(MAC, 'videoinput')).toBe('c-phone');
    expect(choosePreferredDevice(MAC, 'audioinput')).toBe('m-phone');
  });

  it('takes the main iPhone camera over Desk View whatever the order', () => {
    expect(choosePreferredDevice([...MAC].reverse(), 'videoinput')).toBe('c-phone');
    const onlyDesk = MAC.filter((d) => d.deviceId !== 'c-phone');
    expect(choosePreferredDevice(onlyDesk, 'videoinput')).toBe('c-desk');
  });

  it('matches "iPhone" in any letter case', () => {
    expect(choosePreferredDevice([cam('a', 'Webcam'), cam('b', 'IPHONE 17 camera')], 'videoinput')).toBe('b');
  });

  it('means the default (undefined) when there is no iPhone', () => {
    const none = MAC.filter((d) => !/iphone/i.test(d.label));
    expect(choosePreferredDevice(none, 'videoinput')).toBeUndefined();
    expect(choosePreferredDevice(none, 'audioinput')).toBeUndefined();
    expect(choosePreferredDevice([], 'audioinput')).toBeUndefined();
  });

  it('does not pick the "default" alias just because it names the iPhone', () => {
    const devices = [mic('default', 'Default - Sam’s iPhone Microphone'), mic('m-phone', 'Sam’s iPhone Microphone')];
    expect(choosePreferredDevice(devices, 'audioinput')).toBe('m-phone');
    expect(choosePreferredDevice([devices[0]], 'audioinput')).toBeUndefined();
  });

  it("puts the user's remembered choice ahead of the iPhone", () => {
    expect(choosePreferredDevice(MAC, 'videoinput', { deviceId: 'c-face', label: 'x' })).toBe('c-face');
    expect(choosePreferredDevice(MAC, 'audioinput', { deviceId: 'm-mac', label: '' })).toBe('m-mac');
  });

  it('finds the remembered device by label when its id has changed', () => {
    const saved = { deviceId: 'old-id', label: 'MacBook Pro Microphone (Built-in)' };
    expect(choosePreferredDevice(MAC, 'audioinput', saved)).toBe('m-mac');
  });

  it('goes back to the iPhone when the remembered device is not connected', () => {
    expect(choosePreferredDevice(MAC, 'videoinput', { deviceId: 'gone', label: 'USB Camera' })).toBe('c-phone');
    expect(choosePreferredDevice(MAC, 'videoinput', { deviceId: 'gone', label: '' })).toBe('c-phone');
  });

  it('never crosses kinds', () => {
    // A remembered microphone id must not select a camera.
    expect(choosePreferredDevice(MAC, 'videoinput', { deviceId: 'm-mac', label: '' })).toBe('c-phone');
  });

  it('cannot choose before permission, when ids and labels are blank', () => {
    const blank = [cam('', ''), mic('', '')];
    expect(labelsAvailable(blank, 'videoinput')).toBe(false);
    expect(devicesOfKind(blank, 'videoinput')).toEqual([]);
    expect(choosePreferredDevice(blank, 'videoinput')).toBeUndefined();
    expect(labelsAvailable(MAC, 'videoinput')).toBe(true);
    expect(labelsAvailable([cam('id-only', '')], 'videoinput')).toBe(false);
  });
});

describe('saved choices', () => {
  it('round-trips per kind', () => {
    const store = memoryStore();
    saveChoice('videoinput', { deviceId: 'c-face', label: 'FaceTime' }, store);
    saveChoice('audioinput', { deviceId: 'm-mac', label: 'Mac mic' }, store);
    expect(loadChoice('videoinput', store)).toEqual({ deviceId: 'c-face', label: 'FaceTime' });
    expect(loadChoice('audioinput', store)).toEqual({ deviceId: 'm-mac', label: 'Mac mic' });
    expect(Object.keys(store.data).sort()).toEqual(['pmidi.device.audioinput', 'pmidi.device.videoinput']);
  });

  it('treats missing, corrupt or wrong-shaped data as no choice', () => {
    expect(loadChoice('videoinput', memoryStore())).toBeNull();
    expect(loadChoice('videoinput', undefined)).toBeNull();
    for (const raw of ['{', 'null', '42', '{"deviceId":7}', '{"deviceId":""}', '"abc"']) {
      expect(loadChoice('videoinput', memoryStore({ 'pmidi.device.videoinput': raw }))).toBeNull();
    }
    expect(loadChoice('videoinput', memoryStore({ 'pmidi.device.videoinput': '{"deviceId":"a"}' }))).toEqual({
      deviceId: 'a',
      label: '',
    });
  });

  it('survives storage that throws', () => {
    const broken: ChoiceStore = {
      getItem: () => {
        throw new Error('denied');
      },
      setItem: () => {
        throw new Error('quota');
      },
    };
    expect(loadChoice('audioinput', broken)).toBeNull();
    expect(() => saveChoice('audioinput', { deviceId: 'a', label: 'b' }, broken)).not.toThrow();
  });
});

describe('describeMediaError', () => {
  function domError(name: string, message = ''): Error {
    const error = new Error(message);
    error.name = name;
    return error;
  }

  it('explains a denied permission and how to fix it', () => {
    expect(describeMediaError('videoinput', domError('NotAllowedError', 'Permission denied')).message).toBe(
      "Camera permission was denied. Allow it in Chrome's site settings and reload.",
    );
    expect(describeMediaError('audioinput', domError('NotAllowedError', 'Permission denied')).message).toBe(
      "Microphone permission was denied. Allow it in Chrome's site settings and reload.",
    );
  });

  it('points at macOS when the system, not the site, is blocking', () => {
    const message = describeMediaError('audioinput', domError('NotAllowedError', 'Permission denied by system')).message;
    expect(message).toContain('System Settings > Privacy & Security > Microphone');
  });

  it('distinguishes "nothing connected" from "the one you picked is gone"', () => {
    expect(describeMediaError('videoinput', domError('NotFoundError')).message).toMatch(/^No camera was found\./);
    expect(describeMediaError('videoinput', domError('NotFoundError'), true).message).toBe(
      'That camera is no longer connected. Choose another one.',
    );
    expect(describeMediaError('audioinput', domError('OverconstrainedError'), true).message).toBe(
      'That microphone is no longer connected. Choose another one.',
    );
  });

  it('suggests another app when the device will not start', () => {
    expect(describeMediaError('videoinput', domError('NotReadableError', 'Could not start video source')).message).toMatch(
      /Another app may be using it/,
    );
  });

  it('keeps the original as the cause, and passes unknown failures through readably', () => {
    const original = domError('WeirdError', 'something odd');
    const described = describeMediaError('audioinput', original);
    expect(described.cause).toBe(original);
    expect(described.message).toBe('Could not open the microphone: something odd');
    expect(describeMediaError('audioinput', { name: 'NotFoundError' }).message).toMatch(/^No microphone was found/);
    expect(describeMediaError('videoinput', 'boom').message).toBe('Could not open the camera: boom');
  });
});
