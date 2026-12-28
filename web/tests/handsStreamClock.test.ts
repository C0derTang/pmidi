import { describe, expect, it } from 'vitest';
import { createStreamClock } from '../src/hands/detector';

describe('stream clock', () => {
  it('passes increasing times through unchanged', () => {
    const clock = createStreamClock();
    expect([100, 133, 167].map((ms) => clock.next('a', ms))).toEqual([100, 133, 167]);
  });

  it('nudges a repeated or earlier time past the last one on the same stream', () => {
    // As seen live: two camera frames that both round to 6121 ms.
    const clock = createStreamClock();
    expect(clock.next('a', 6121)).toBe(6121);
    expect(clock.next('a', 6121)).toBe(6122);
    expect(clock.next('a', 6120)).toBe(6123);
    expect(clock.next('a', 6200)).toBe(6200);
  });

  it('keeps streams apart, and starts a forgotten stream afresh', () => {
    const clock = createStreamClock();
    clock.next('a', 500);
    expect(clock.next('b', 500)).toBe(500);
    clock.forget('a');
    expect(clock.next('a', 400)).toBe(400);
  });
});
