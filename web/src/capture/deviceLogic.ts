/**
 * The decisions behind device selection, kept free of browser calls so they
 * run under vitest in node: which device to prefer, how the user's choice is
 * remembered, and how a getUserMedia failure is worded.
 */

export type DeviceKind = 'videoinput' | 'audioinput';

/** The fields of MediaDeviceInfo that matter here. */
export interface DeviceEntry {
  deviceId: string;
  kind: string;
  label: string;
}

/** The user's last explicit pick for one kind of device. */
export interface SavedChoice {
  deviceId: string;
  /** Kept as a fallback, because browsers can reissue device ids. */
  label: string;
}

/** Just enough of the Storage interface, so tests can pass a plain object. */
export interface ChoiceStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

const IPHONE = /iphone/i;
/** Continuity Camera also offers a "Desk View" camera, which is not the one we want. */
const DESK_VIEW = /desk\s*view/i;
/** Chrome's stand-ins for "whatever the system default is". */
const ALIASES = new Set(['default', 'communications']);

const NOUN: Record<DeviceKind, string> = { videoinput: 'camera', audioinput: 'microphone' };

export function deviceNoun(kind: DeviceKind): string {
  return NOUN[kind];
}

function storageKey(kind: DeviceKind): string {
  return `pmidi.device.${kind}`;
}

export function loadChoice(kind: DeviceKind, store: ChoiceStore | undefined): SavedChoice | null {
  try {
    const raw = store?.getItem(storageKey(kind));
    if (!raw) return null;
    const data: unknown = JSON.parse(raw);
    if (typeof data !== 'object' || data === null) return null;
    const { deviceId, label } = data as Record<string, unknown>;
    if (typeof deviceId !== 'string' || deviceId === '') return null;
    return { deviceId, label: typeof label === 'string' ? label : '' };
  } catch {
    return null;
  }
}

export function saveChoice(
  kind: DeviceKind,
  choice: SavedChoice,
  store: ChoiceStore | undefined,
): void {
  try {
    store?.setItem(storageKey(kind), JSON.stringify(choice));
  } catch {
    // Storage full or blocked. The choice simply is not remembered.
  }
}

/** Devices of one kind that can actually be asked for. */
export function devicesOfKind(devices: readonly DeviceEntry[], kind: DeviceKind): DeviceEntry[] {
  return devices.filter((device) => device.kind === kind && device.deviceId !== '');
}

/**
 * Labels (and usable ids) are hidden until the user has granted permission
 * for that kind of device at least once.
 */
export function labelsAvailable(devices: readonly DeviceEntry[], kind: DeviceKind): boolean {
  return devicesOfKind(devices, kind).some((device) => device.label !== '');
}

/**
 * Which device to open when the caller did not name one. Returns a device
 * id, or undefined to mean "the system default".
 *
 *  1. The user's remembered choice, if that device is present (matched by id,
 *     then by label).
 *  2. An iPhone, the Desk View camera last.
 *  3. The default.
 */
export function choosePreferredDevice(
  devices: readonly DeviceEntry[],
  kind: DeviceKind,
  saved?: SavedChoice | null,
): string | undefined {
  const candidates = devicesOfKind(devices, kind);

  if (saved) {
    const byId = candidates.find((device) => device.deviceId === saved.deviceId);
    if (byId) return byId.deviceId;
    if (saved.label !== '') {
      const byLabel = candidates.find((device) => device.label === saved.label);
      if (byLabel) return byLabel.deviceId;
    }
  }

  const iphones = candidates.filter(
    (device) => IPHONE.test(device.label) && !ALIASES.has(device.deviceId),
  );
  const best = iphones.find((device) => !DESK_VIEW.test(device.label)) ?? iphones[0];
  return best?.deviceId;
}

/**
 * Turn a getUserMedia failure into an error a person can act on. The
 * original is kept as `cause`.
 *
 * `requested` is true when a specific device was asked for.
 */
export function describeMediaError(kind: DeviceKind, error: unknown, requested = false): Error {
  const noun = NOUN[kind];
  const title = noun[0].toUpperCase() + noun.slice(1);
  const name = error instanceof Error || isNamed(error) ? error.name : '';
  const detail = error instanceof Error || isNamed(error) ? String(error.message ?? '') : String(error);

  let message: string;
  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      message = /system/i.test(detail)
        ? `macOS is blocking Chrome from using the ${noun}. Allow Google Chrome under System Settings > Privacy & Security > ${title}, then restart Chrome.`
        : `${title} permission was denied. Allow it in Chrome's site settings and reload.`;
      break;
    case 'NotFoundError':
    case 'DevicesNotFoundError':
      message = requested
        ? `That ${noun} is no longer connected. Choose another one.`
        : `No ${noun} was found. Connect one, or bring the iPhone close to the Mac and unlock it, then try again.`;
      break;
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      message = requested
        ? `That ${noun} is no longer connected. Choose another one.`
        : `No ${noun} could provide the requested format. Try a different ${noun}.`;
      break;
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      message = `The ${noun} could not be started. Another app may be using it; close that app and try again.`;
      break;
    default:
      message = `Could not open the ${noun}${detail ? `: ${detail}` : '.'}`;
  }
  return new Error(message, { cause: error });
}

function isNamed(value: unknown): value is { name: string; message?: unknown } {
  return (
    typeof value === 'object' &&
    value !== null &&
    typeof (value as { name?: unknown }).name === 'string'
  );
}
