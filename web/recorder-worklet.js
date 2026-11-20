/**
 * Captures raw microphone samples and posts them to the page.
 *
 * An AudioWorklet rather than MediaRecorder, because MediaRecorder produces
 * WebM/Opus and the server would then need ffmpeg or PyAV to decode it. Raw
 * float samples become a WAV in a dozen lines of JavaScript, which soundfile
 * already reads and `speech.stt.resample` already resamples.
 *
 * It runs on the audio thread, so it does the least possible: copy the block
 * and hand it over. Anything slow here produces dropouts, not lag.
 */
class RecorderProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel && channel.length) {
      // Copied, not referenced: the runtime reuses this buffer for the next
      // block, exactly like the PortAudio callback in speech/capture.py.
      this.port.postMessage(new Float32Array(channel));
    }
    return true;
  }
}

registerProcessor("recorder", RecorderProcessor);
