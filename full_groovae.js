const fs = require("fs");
const path = require("path");
function fullModel() {
    const bytes = fs.readFileSync(path.join(__dirname, "full_groovae.f32"));
    const weights = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    let cursor = 0;
    const take = size => { const d = weights.subarray(cursor, cursor + size); cursor += size; return d; };
    const layer = (input, output) => ({kernel: take(input * output), bias: take(output)});
    const references = [take(256), take(256)];
    const initial = layer(256, 1024), cells = [layer(539, 1024), layer(512, 1024)], projection = layer(256, 27);
    if (cursor !== weights.length) throw Error("Incorrect full GrooVAE file size");
    const kit = [36,38,42,46,43,45,50,49,69];
    const sigmoid = x => 1 / (1 + Math.exp(-x));
    const dot = (x, y) => x.reduce((sum, v, i) => sum + v * y[i], 0);
    function dense(input, l) {
        const result = l.bias.slice();
        for (let i = 0; i < input.length; i++) {
            const v = input[i]; if (v === 0) continue;
            const base = i * result.length;
            for (let j = 0; j < result.length; j++) result[j] += v * l.kernel[base + j];
        }
        return result;
    }
    return function decode(amount, audition=0, target=-1, useModel=true) {
        if (target === 0) amount = 0; else if (target === 1) amount = 1;   // "ballad only" / "groove only" = the two ends
        const [a, b] = references;
        const angle = Math.acos(Math.max(-1, Math.min(1, dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b)))));
        const z = amount <= 0 ? a : amount >= 1 ? b : a.map((v, i) => (Math.sin((1 - amount) * angle) * v + Math.sin(amount * angle) * b[i]) / Math.sin(angle));
        const state = dense(z, initial).map(Math.tanh);
        let feedback = new Float32Array(27);
        const hits = [];
        for (let s = 0; s < 32; s++) {
            let x = Array.from(feedback).concat(Array.from(z));
            for (let l = 0; l < 2; l++) {
                const base = l * 512, hidden = state.subarray(base + 256, base + 512);
                const gates = dense(x.concat(Array.from(hidden)), cells[l]);
                for (let j = 0; j < 256; j++) {
                    const c = sigmoid(gates[512 + j] + 1) * state[base + j] + sigmoid(gates[j]) * Math.tanh(gates[256 + j]);
                    state[base + j] = c;
                    hidden[j] = sigmoid(gates[768 + j]) * Math.tanh(c);
                }
                x = Array.from(hidden);
            }
            const r = dense(x, projection), step = new Float32Array(27);
            for (let d = 0; d < 9; d++) {
                step[d] = r[d] > 0 ? 1 : 0; step[9 + d] = sigmoid(r[9 + d]); step[18 + d] = Math.tanh(r[18 + d]);
                if (step[d]) hits.push([s, kit[d], step[9 + d], -step[18 + d] / 2]);   // offset in 16ths, + = late
            }
            feedback = step;
        }
        // keep the beat steady: put the middle of the on-beat hits on the grid (the source drummers play ahead of the click)
        const beats = hits.filter(h => h[0] % 4 === 0).map(h => h[3]).sort((p, q) => p - q);
        const centre = beats.length ? beats[Math.floor(beats.length / 2)] : 0;
        return hits.map(([s, note, vel, off]) => useModel ? [s, note, vel, Math.max(-0.5, Math.min(0.5, off - centre)) / 4] : [s, note, 0.75, 0]);
    };
}
module.exports = {fullModel};
