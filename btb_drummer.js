// Behind the Beat · THE DRUMMER
// One steady beat plays the whole time. The players don't change the beat; they change its FEEL,
// the way GrooVAE groove transfer does: the same hits, with new timing and dynamics.
//
// There are two complete feels, and the head moves the drums smoothly between them:
//   BALLAD (head free)          sparse: a soft live hat on the beats with a swung skip after 2 and 4,
//                               cross-stick on 2 and 4 laid back, one feathered kick per bar, no ghosts
//   GROOVE (head on the foot)   straight 8th hats with strong accents, full snare in the pocket, ghost notes,
//                               open hat at the end of bar 2, timing and dynamics from GrooVAE takes A and B
//   Every hit has a ballad version and a groove version (velocity and timing). The FEEL value
//   (0 = BALLAD, 1 = GROOVE, from the head) sets how far between the two each hit plays.
//
//   foot (pedal or taps)            -> tempo
//   how much the head moves         -> dynamics, and pocket depth inside GROOVE
//   fills         -> only when the foot keeps a steady tempo: after 4 steady bars in a row, a fill on the
//                    next bar and a crash after it; same kit and feel. Any wobble starts the count over.
//                    ("fills 2|4|8" = steady bars needed, "fills 0" = off)
//   head back     -> REMOVED (no drop-out)
//   sections      -> OFF by default: no kit changes or new sections, so nothing interrupts
//                    the pocket. Send "sections 1" to bring back cue -> fill -> next kit.
//   head back     -> breakdown while the head is held back; the drums come back when it returns
//
// Max [js] object (ES5). Notes are timed by native Max objects in [p groove-player].
// In:  energy f · lock f · nod · cue · lift 0|1 · tap · bpm f · tempo f · barend · start · stop · drop · load · gvtake A|B ...
// Out: coll <row> · take <offset> · scale f · latency ms · interval ms · run 0|1 · bright f · file <voice> <name>
//      status <text> · state <text> · feel f · mode 0|1 · gauge f · gaugetext <text> · gen <temperature>

post("btb_drummer: loaded (foot-locked tempo, fills on a steady tempo, no sections, no head-back drop) 2026-12-07\n");
inlets = 1;
outlets = 1;
autowatch = 1;

var BASE_BPM = 76;     // GrooVAE timing was measured at this tempo
var LATENCY = 25;      // ms added to every hit so early GrooVAE notes can still play

// GM note numbers used inside the patch
var KICK = 36, SNARE = 38, GHOST = 40, RIM = 37, HAT = 42, OHH = 46, TOM_LO = 45, TOM_HI = 50, CRASH = 49, SOFTHAT = 69;

// ---------- the kits (one-shots from Beat Butcha 6) ----------
var KITS = [
	{ name: "Kit 1", kick: "aud_36.wav", snare: "aud_38.wav", hat: "aud_42.wav", ohh: "btb_k1_ohh.wav" },
	{ name: "Kit 2", kick: "btb_k2_kick.wav", snare: "btb_k2_snare.wav", hat: "btb_k2_hat.wav", ohh: "btb_k2_ohh.wav" },
	{ name: "Kit 3", kick: "btb_k3_kick.wav", snare: "btb_k3_snare.wav", hat: "btb_k3_hat.wav", ohh: "btb_k3_ohh.wav" }
];
var SHARED = {  ghost: "brush_tap.wav", rim: "dry-brush-snare.wav", jazzy: "jazzy-snare-brush.wav", crash: "aud_49.wav", softhat: "aud_69.wav", shaker: "btb_shaker.wav", tom_low: "btb_tom_low.wav", tom_high: "btb_tom_high.wav" };

// ---------- the beat (2 bars = 32 sixteenth steps). Every hit either feel can use. ----------
// Hits that one feel doesn't use play at velocity 0 there, so they fade in and out between the feels.
var BEAT = [];
(function () {
	[0, 8, 16, 24, 26].forEach(function (st) { BEAT.push([st, KICK, 100, "beat"]); });
	[4, 12, 20, 28].forEach(function (st) { BEAT.push([st, SNARE, 100, "beat"]); BEAT.push([st, RIM, 100, "beat"]); });
	[7, 15, 23].forEach(function (st) { BEAT.push([st, GHOST, 100, "beat"]); });
	for (var st = 0; st < 32; st += 2) { BEAT.push([st, HAT, 100, "beat"]); BEAT.push([st, SOFTHAT, 100, "beat"]); }
	BEAT.push([30, OHH, 100, "beat"]);
})();
var BREAKDOWN = [[0, KICK, 100], [16, KICK, 100], [12, SNARE, 50], [28, SNARE, 50], [0, HAT, 45], [8, HAT, 45], [16, HAT, 45], [24, HAT, 45]];
var FILL = [[12, SNARE, 60], [13, SNARE, 75], [14, TOM_HI, 90], [15, TOM_LO, 105], [28, SNARE, 60], [29, SNARE, 75], [30, TOM_HI, 95], [31, TOM_LO, 110]];

// Transfer output is indexed by both sixteenth step and kit pitch.
var modelNames = ["Learned Score", "Full GrooVAE", "Hybrid (voice split)", "Learned Score + retrained decoder", "Decoder only \u00b7 matched references", "Encoder + decoder \u00b7 matched references"];
var decodedModel = 0;
var decodedNotes = [], listening = 0, liveHits = {}, readyFeel = null, manualMode = true, sliderValue = 0;
var lastRequested = -1;
function requestFeel(v) {
    var amount = Math.round(100 * Math.max(0, Math.min(1, v))) / 100;
    if (amount === lastRequested) return;
    lastRequested = amount;
    outlet(0, "gen", amount);
}
var crossingPosition = 0;
function crossstep() {
    if (!running || !manualMode) return;
    var delta = sliderValue - crossingPosition;
    crossingPosition += Math.max(-1/32,Math.min(1/32,delta));
    requestFeel(crossingPosition);
}
function slider(v) {
    sliderValue = Math.max(0, Math.min(1, v));
    if (manualMode && !running) { crossingPosition=sliderValue; requestFeel(sliderValue); }
}
function manual(v) {
    manualMode = Boolean(v);
    if (manualMode) {
        dropped = 0; fillBar = 0; fillNext = 0; crashNext = 0;
        bpm = startTempo; dyn = 1; outlet(0, "interval", 15000 / bpm);
        applyTone();
    }
    requestFeel(manualMode ? sliderValue : lockNow);
}
function transfer(notes) {
    var result = [];
    for (var i = 0; i < notes.length; i++) {
        var n = notes[i], st = n[0], pitch = n[1];
        if (n[3] !== "beat") { result.push(n.slice(0,3).concat([0])); continue; }
        var hit = liveHits[st + "/" + pitch];
        if (!hit) continue;
        result.push([st,pitch,Math.round(127*hit[0]),hit[1]*60000/bpm]);
    }
    return result;
}
function smoothstep(lo, hi, x) { var t = Math.max(0, Math.min(1, (x - lo) / (hi - lo))); return t * t * (3 - 2 * t); }

// ---------- state ----------
var startTempo = 82, bpm = 82, footTarget = 0, running = 0, slot = 0, amount = 0, blend = 0;
var mix = 0, dyn = 0.75;       // mix: 0 = BALLAD ... 1 = GROOVE
var kit = 0, dropped = 0, fillNext = 0, fillBar = 0, crashNext = 0;
var energySum = 0, energyN = 0, energyNow = 0, tapsThisBar = 0, countTaps = [];
var lastState = "", barCount = 0;

function now() { return new Date().getTime(); }
function status(t) { outlet(0, "status", t); }

var hatAmp = Math.pow(10,-2/20), hatTiming = 0.6;
function hatdb(value) { hatAmp=Math.pow(10,Math.max(-30,Math.min(0,value))/20); play(build()); }
function hatquant(value) { hatTiming=1-Math.max(0,Math.min(100,value))/100; play(build()); }
function build() {
	var notes = decodedNotes.map(function(n) { return [n[0],n[1],Math.round(127*n[2]*(!listening && (n[1]===42 || n[1]===46) ? hatAmp : 1)),n[3]*60000/bpm*((!listening && (n[1]===42 || n[1]===46)) ? hatTiming : 1)]; });
	if (manualMode) return notes;
	// fill and crash bars keep the same decoded part: the fill replaces the last beat of the bar, the crash lands on 1
	if (fillBar) notes = notes.filter(function (n) { return n[0] % 16 < 12; }).concat(FILL.map(function (n) { return [n[0], n[1], n[2], 0]; }));
	if (crashNext) notes.push([0, CRASH, 110, 0], [16, CRASH, 110, 0]);
	return notes;
}

// write the pattern into the unused half of the [coll], then switch to it (no gaps while writing)
function play(notes) {
	slot = 1 - slot;
	var base = slot * 100, byStep = {}, s, j;
	for (var i = 0; i < notes.length; i++) if (notes[i][2] > 0) (byStep[notes[i][0]] = byStep[notes[i][0]] || []).push(notes[i]);
	for (s = 0; s < 32; s++) outlet(0, "coll", "remove", base + s);
	for (s in byStep) {
		var row = [base + Number(s)];
		for (j = 0; j < byStep[s].length; j++) row.push(byStep[s][j][1], byStep[s][j][2], byStep[s][j][3]);
		outlet(0, ["coll"].concat(row));
	}
	outlet(0, "take", base);
	outlet(0, "scale", 1);                // offsets are already in real ms at the current tempo
	outlet(0, "latency", Math.ceil(7500 / bpm) + 1);
	outlet(0, "interval", 15000 / bpm);
}

function loadKit(k) {
	kit = k;
	post("btb: loading " + KITS[k].name + " (" + KITS[k].kick + ", " + KITS[k].snare + ", " + KITS[k].hat + ")\n");
	var K = KITS[k];
	outlet(0, "file", "kick", K.kick); outlet(0, "file", "snare", K.snare);
	outlet(0, "file", "hat", K.hat); outlet(0, "file", "ohh", K.ohh);
}

function load() {
	for (var v in SHARED) outlet(0, "file", v, SHARED[v]);
	loadKit(0);
	decide();
	status("ready · " + KITS[kit].name);
}
function loadbang() { load(); }

var toneEnabled = true;
function applyTone() { outlet(0,"bright",toneEnabled ? mix : 1); }
function tone(v) { toneEnabled = Boolean(v); applyTone(); }
function decide() {
	applyTone();
    play(build());
	outlet(0, "feel", mix);
	outlet(0, "mode", mix >= 0.5 ? 1 : 0);                              // 0 = BALLAD · 1 = GROOVE
	var pct = Math.round(mix * 100);
    outlet(0, "state", readyFeel === null ? "Waiting for decoder" : listening ? (listening===1 ? "Source A: lo-fi" : "Source B: syncopated funk") : modelNames[decodedModel] + " | " + pct + "% toward B");
    outlet(0, "gauge", mix);
    outlet(0, "gaugetext", "Live groove transfer: " + pct + "%");
    post("btb bar " + (++barCount) + " · " + Math.round(bpm) + " bpm · "  + pct + "%" + "\n");
}

function start() {
	if (running) return;
    if (manualMode) { dyn=1; applyTone(); }
    if (readyFeel !== null) mix=readyFeel;
	running = 1; dropped = 0; fillNext = 0; fillBar = 0; crashNext = 0; barsPlayed = 0; steadyBars = 0; barPresses = []; barStartBpm = 0;
	bpm = startTempo; footTarget = 0;
	decide();
	outlet(0, "run", 1);
	post("btb: drums started at " + Math.round(bpm) + " bpm\n");
	status("playing · " + Math.round(bpm) + " bpm");
}

function stop() { nextPhrase = null; running = 0; dropped = 0; fillNext = 0; fillBar = 0; outlet(0, "run", 0); status("stopped"); }

// last 16th of every bar: read the head and foot over that bar and set the feel for the next bar
var nextPhrase = null;
function nexttake() {
    if (running && Number(arguments[0]) === lastRequested) nextPhrase = arrayfromargs(arguments);
}
function barend(phraseEnd) {
	if (!running) return;
	if (phraseEnd && nextPhrase && Number(nextPhrase[0]) === lastRequested) gvtake.apply(this, nextPhrase);
	markClock();
	var e = energyN ? energySum / energyN : energyNow;
	var footActive = tapsThisBar > 0;
	// feel: the head's FEEL value moves the drums between BALLAD and GROOVE, a little sticky at the ends
	if (readyFeel !== null) mix = readyFeel;
    dyn = manualMode ? 1 : 0.5 + 0.6 * smoothstep(0.03,0.5,e);
    energySum = 0; energyN = 0; tapsThisBar = 0;
    crashNext = 0;
	barsPlayed++;
	if (fillBar) {
		fillBar = 0; crashNext = 1;                        // crash on the downbeat after a fill
		if (SECTIONS) {
			loadKit((kit + 1) % KITS.length);
			requestFeel(manualMode ? sliderValue : lockNow);   // ask live GrooVAE for a fresh feel
			status("new section · " + KITS[kit].name);
		} else status("fill · crash next · " + Math.round(bpm) + " bpm");
	} else if (fillNext) {
		fillNext = 0; fillBar = 1; dropped = 0;
		status("fill");
	} else {
		// steady bars in a row, and the whole run within 4% of where it started (so a slow speed-up doesn't count)
		if (!barWasSteady()) steadyBars = 0;
		else if (!steadyBars || Math.abs(bpm / runBpm - 1) > 0.04) { steadyBars = 1; runBpm = bpm; }
		else steadyBars++;
		if (FILL_AFTER && !dropped && steadyBars >= FILL_AFTER) {
			fillBar = 1; steadyBars = 0;                       // the tempo has held: fill on the next bar
			status("tempo held " + FILL_AFTER + " bars · fill next bar · " + Math.round(bpm) + " bpm");
		} else status((FILL_AFTER ? "steady " + steadyBars + " of " + FILL_AFTER + " · " : "") + Math.round(bpm) + " bpm");
	}
	// the last press of this bar also starts the next bar's interval chain
	barPresses = barPresses.length ? [barPresses[barPresses.length - 1]] : [];
	barStartBpm = bpm;
	decide();
}

var lockNow = 0;
// live feel from the body, about 10 times a second: move the ballad-to-groove meter right away
function lock(v) {
	lockNow = v; if (manualMode) return; requestFeel(v);
	outlet(0, "gauge", v);
	var cells = Math.round(v * 20), bar = "";
	for (var c = 0; c < 20; c++) bar += c < cells ? "#" : (c === 6 || c === 11 ? "|" : ".");
	outlet(0, "gaugetext", "BALLAD [" + bar + "] GROOVE  " + (Math.round(v * 100) / 100));
}
function energy(v) { if (manualMode) return; energyNow = v; energySum += v; energyN++;  }
function nod() { }                                   // groove nods show on the gauges; they don't change the beat
var SECTIONS = 0;                                     // new sections (kit changes) on a cue: off (see header)
// FILLS come from a STEADY TEMPO: a bar is steady when the foot pressed in it at least twice, every press
// interval is within 6% of the bar's median, and the tempo moved less than 3% across the bar.
// After FILL_AFTER steady bars in a row: a fill on the next bar, then a crash. Then the count starts over.
var FILL_AFTER = 4, steadyBars = 0, barsPlayed = 0, barPresses = [], barStartBpm = 0, runBpm = 0;   // runBpm: tempo when the steady run began
function fills(n) { FILL_AFTER = Math.max(0, Math.round(Number(n) || 0)); steadyBars = 0; status(FILL_AFTER ? "a fill after " + FILL_AFTER + " steady bars" : "fills off"); }
function barWasSteady() {
	var iv = [], i;
	for (i = 1; i < barPresses.length; i++) iv.push(barPresses[i] - barPresses[i - 1]);
	if (!iv.length) return false;
	var sorted = iv.slice().sort(function (a, b) { return a - b; }), med = sorted[Math.floor(sorted.length / 2)];
	for (i = 0; i < iv.length; i++) if (Math.abs(iv[i] / med - 1) > 0.06) return false;
	return barStartBpm > 0 && Math.abs(bpm / barStartBpm - 1) < 0.03;
}
function sections(v) { SECTIONS = v ? 1 : 0; status(SECTIONS ? "sections on: cue plays a fill, then the next kit" : "sections off"); }
function cue() { if (manualMode) return;
	if (!SECTIONS) { status("sections are off (send sections 1 to use fills)"); return; }
	if (running) { fillNext = 1; status(dropped ? "cue: back in after a fill" : "cue: fill, then a new section"); }
}
function drop() { if (manualMode) return; if (!running || dropped) return; dropped = 1; decide(); status("breakdown · nod to come back in"); }
function lift(v) { return;                             // head-back drop-out removed
	if (manualMode) return;
	if (v) drop();
	else if (running && dropped) { dropped = 0; decide(); status("back in · playing · " + Math.round(bpm) + " bpm"); }
}

function tap() { if (manualMode) return;
	if (running) { tapsThisBar++; return; }
	var t = now();
	if (countTaps.length && t - countTaps[countTaps.length - 1] > 2000) countTaps = [];
	countTaps.push(t);
	if (countTaps.length > 4) countTaps.shift();
	if (countTaps.length < 4) { status("count-in " + countTaps.length + " of 4"); return; }
	var iv = [countTaps[1] - countTaps[0], countTaps[2] - countTaps[1], countTaps[3] - countTaps[2]];
	countTaps = [];
	if (Math.max(iv[0], iv[1], iv[2]) / Math.min(iv[0], iv[1], iv[2]) > 1.35) { status("count-in was uneven, try again"); return; }
	startTempo = fold(60000 / ((iv[0] + iv[1] + iv[2]) / 3));
	start();
}
function fold(b) { while (b > 140) b /= 2; while (b < 55) b *= 2; return Math.round(b); }

// new feel from live GrooVAE ([node.script btb_groovae.js]): gvtake A|B step note velocity ms ...
function gvtake() {
    nextPhrase = null;
    var data = arrayfromargs(arguments), value = data.shift();
    var mode = data.shift();
    var model = data.shift();
    if (data.length % 4) return;
    var changed = mode !== listening || model !== decodedModel; listening = mode; messnamed("btb_refmode","refmode",mode);
    decodedModel = model;
    decodedNotes = [];
    for (var k=0;k<data.length;k+=4) decodedNotes.push(data.slice(k,k+4));
    var hits = {};
    for (var i=0; i<data.length; i+=4) hits[data[i]+"/"+data[i+1]] = [data[i+2],data[i+3]];
    liveHits = hits; readyFeel = value;
    if (changed || !running || value !== mix) { mix = value; decide(); }
}
// starting tempo, set in the patch
function tempo(v) { startTempo = Math.max(50, Math.min(160, v)); if (!running) { bpm = startTempo; outlet(0, "interval", 15000 / bpm); } status("start tempo " + startTempo + " bpm"); }

// ---------- following the foot in real time ----------
// TEMPO: every press sends a tempo (btb_features checks it against the press before).
//   Presses every 2 beats, or twice a beat, are read as the same tempo. A big change is taken
//   once two readings in a row agree.
// PHASE: on every press, the drummer finds its nearest beat and stretches or shrinks the NEXT beat
//   to close most of the gap, so the drums sit on the foot within a beat or two and stay there.
var FOLLOW = { tempo: 0.5, phase: 0.8, footLagMs: 40, maxNudge: 0.4, on: 1 };   // tempo smoothed a little; phase snaps every press
var pendingBpm = 0, clockT = 0, clockI = 0, nudge = 0, nudgeTask = null;
function sendInterval() { outlet(0, "interval", 15000 / bpm + nudge); }
function footBpm(v) { if (manualMode) return;
	if (!running || v <= 0) return;
	// the tempo the foot gives, as it is. Only halved or doubled if it falls outside 50-160 bpm
	// (no more pulling toward the current tempo, which made a fast foot read as half speed)
	var best = v;
	while (best > 160) best /= 2;
	while (best < 50) best *= 2;
	if (Math.abs(best - bpm) / bpm > 0.25) {                               // a big change: wait for a second reading
		if (pendingBpm && Math.abs(best / pendingBpm - 1) < 0.08) { bpm = Math.max(50, Math.min(160, best)); pendingBpm = 0; sendInterval(); }
		else pendingBpm = best;
		return;
	}
	pendingBpm = 0;
	bpm = Math.max(50, Math.min(160, bpm + (best - bpm) * FOLLOW.tempo));
	sendInterval();
}
// where the drummer's beats are: barend arrives on the last 16th of a bar, so the next downbeat is one 16th later
function markClock() { var I = 15000 / bpm + nudge; clockT = now() + I; clockI = 15000 / bpm; }
function press(ago) { if (manualMode) return;
	if (!running) { tap(); return; }
	tapsThisBar++;
	barPresses.push(now() - (ago || 0));
	if (!FOLLOW.on || !clockT) return;
	var beat = 4 * clockI, tp = now() - (ago || 0) - FOLLOW.footLagMs;   // when the foot really landed
	var k = Math.round((tp - clockT) / beat), heard = clockT + k * beat + Math.ceil(7500 / bpm) + 1;   // nearest drum beat, as heard
	var err = tp - heard;                                                // + = the drums are early: slow the next beat a little
	if (Math.abs(err) > beat / 2) return;
	var shift = Math.max(-FOLLOW.maxNudge * beat, Math.min(FOLLOW.maxNudge * beat, FOLLOW.phase * err));
	nudge = shift / 4;                                                   // spread over the 4 sixteenths of the next beat
	clockT += shift;
	sendInterval();
	if (!nudgeTask) nudgeTask = new Task(function () { nudge = 0; sendInterval(); }, this);
	nudgeTask.cancel(); nudgeTask.schedule(beat + shift);
}
function follow(on) { FOLLOW.on = on ? 1 : 0; }
function footlag(ms) { FOLLOW.footLagMs = Number(ms) || 0; }

function anything() {
	var a = arrayfromargs(arguments);
	if (messagename === "bpm") footBpm(a[0]);
	else if (messagename === "press") press(a[0]);
	else post("btb_drummer: unknown message " + messagename + "\n");
}
