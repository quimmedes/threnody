// Manifest + buffer loading: codec selection (Ogg Vorbis, AAC/m4a fallback for Safari), de-duplicated
// fetch/decode with bounded concurrency, simple memory accounting.

export class Loader {
  constructor(ctx, manifest, baseUrl, format) {
    this.ctx = ctx;
    this.manifest = manifest;
    this.baseUrl = baseUrl.endsWith('/') ? baseUrl : baseUrl + '/';
    this.format = format || Loader.detectFormat();
    this.buffers = new Map(); // name -> AudioBuffer
    this.pending = new Map(); // name -> Promise<AudioBuffer>
    this.failed = new Map(); // name -> error string
    this.active = 0;
    this.queue = [];
    this.maxConcurrent = 6;
    this.bytesDecoded = 0;
  }

  static detectFormat() {
    try {
      if (typeof document !== 'undefined') {
        const a = document.createElement('audio');
        const ogg = a.canPlayType && a.canPlayType('audio/ogg; codecs="vorbis"');
        if (ogg) return 'ogg';
        const m4a = a.canPlayType && a.canPlayType('audio/mp4; codecs="mp4a.40.2"');
        if (m4a) return 'm4a';
      }
    } catch (e) { /* fallthrough */ }
    return 'ogg';
  }

  has(name) { return !!this.manifest.sounds[name]; }
  get(name) { return this.buffers.get(name) || null; }
  isLoaded(name) { return this.buffers.has(name); }

  url(name) {
    const def = this.manifest.sounds[name];
    return this.baseUrl + def.file + '.' + this.format;
  }

  load(name) {
    if (this.buffers.has(name)) return Promise.resolve(this.buffers.get(name));
    if (this.pending.has(name)) return this.pending.get(name);
    const def = this.manifest.sounds[name];
    if (!def) return Promise.reject(new Error(`unknown sound "${name}"`));
    const p = new Promise((resolve, reject) => {
      this.queue.push({ name, resolve, reject });
      this._pump();
    });
    this.pending.set(name, p);
    return p;
  }

  loadMany(names) {
    return Promise.allSettled(names.map((n) => this.load(n)));
  }

  _pump() {
    while (this.active < this.maxConcurrent && this.queue.length) {
      const job = this.queue.shift();
      this.active++;
      this._fetchDecode(job.name)
        .then((buf) => {
          this.buffers.set(job.name, buf);
          this.bytesDecoded += buf.length * buf.numberOfChannels * 4;
          this.pending.delete(job.name);
          job.resolve(buf);
        })
        .catch((err) => {
          this.pending.delete(job.name);
          this.failed.set(job.name, String(err && err.message ? err.message : err));
          job.reject(err);
        })
        .finally(() => {
          this.active--;
          this._pump();
        });
    }
  }

  async _fetchDecode(name) {
    let url = this.url(name);
    let res = await fetch(url);
    if (!res.ok && this.format === 'ogg') { // try the other container if missing
      url = url.replace(/\.ogg$/, '.m4a');
      res = await fetch(url);
    }
    if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
    const data = await res.arrayBuffer();
    return await new Promise((resolve, reject) => {
      const p = this.ctx.decodeAudioData(data, resolve, reject);
      if (p && typeof p.then === 'function') p.then(resolve, reject);
    });
  }

  unload(name) {
    const b = this.buffers.get(name);
    if (b) this.bytesDecoded -= b.length * b.numberOfChannels * 4;
    this.buffers.delete(name);
  }
}
