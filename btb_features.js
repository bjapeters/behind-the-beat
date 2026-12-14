// Behind the Beat · THE BODY
// Turns the two WitMotion IMUs (via imu2osc) into the cues musicians give each other.
// Max [js] object, ES5.
//
// In:   head /imu/AX 0.12 ...   foot /imu/AX 0.12 ...   (from the sensors subpatch)
//       calibrate | pitchaxis auto|X|Y|Z | pitchsign 1|-1 | set <name> <value> | bang (sample-rate check)
// Out 0 (display):   movement f · lock f · pulse f · match f · pitch f · nod · cue · drop 0|1 · tap · tempo f · rate head|foot f
// Out 1 (drummer):   energy f · lock f · nod · cue · lift 0|1 · tap · bpm f
//
// Head:  feel       pulse (rhythmic motion) x match (fits the foot's tempo) -> GROOVE (1) or SOFT (0)
//        movement   how much the head is moving                         -> dynamics and pocket depth
//        cue nod    OFF by default (set cueOn 1 to bring it back): one deep nod -> fill, then next section
//        lift       REMOVED: tilting the head back does nothing (the drop-out is gone)
// Foot:  pedal presses or toe taps, counted where the foot lands       -> tempo; four steady taps count in
//
// ALIGNED FRAMES. Both sensors are read the same way, however they are strapped on:
//   1. rest: "calibrate" records which way gravity points for each sensor (sit still, head level, foot resting)
//   2. axis: each sensor learns its own nod or press axis from its movement, keeping only rotation that is
//      orthogonal to gravity (twists and turns are ignored). So both measure the same thing: tilting forward and back.
//   3. sign: moving AWAY from rest is +. Head nodding forward is +, toe pressing down is +.
//      A release (foot coming back up) is -, so it is never counted as a press.
//   4. event: head nods and foot presses use the same detector, the bottom of the + motion
//      (where the head stops going down, where the foot lands).
// "pitchaxis X|Y|Z" switches the head back to a fixed axis, and "pitchsign -1" flips the head. "pitchaxis auto" undoes it.

post("btb_features: loaded (aligned sensors, direction-aware foot, no cue nod, no head-back drop) 2026-12-07\n");
inlets = 1;
outlets = 2;
autowatch = 1;

var PARAMS = {
	energyFloor: 1,   // deg/s of head rotation that counts as "not moving"
	energyCeil: 25,   // deg/s that counts as full movement
	energyTau: 0.25,   // seconds of smoothing on movement
	nodDps: 12,      // a nod: the head moves down at least this fast (deg/s) before turning back up       // a groove nod passes this rotation speed
	cueOn: 0,         // big cue nod -> fill. Off: deep nods count only as ordinary nods
	cueDps: 60,       // a cue nod moves at least this fast (deg/s)...
	cueDeg: 22,       // ...and dips deeper than groove nods: this far forward from neutral
	cueGapMs: 700,    // minimum time between cues
	liftDeg: 15,      // head tilted back this far from neutral = lift
	liftMs: 450,      // lift held this long = drop-out
	tapG: 0.55,       // foot tap: acceleration spike above 1 g by this much
	tapGapMs: 250,    // minimum time between taps
	pressDps: 16,     // a pedal press: the foot tilts down faster than this (deg/s). Lower = more sensitive
	footLearnDps: 6,  // foot motion faster than this teaches it the press axis
	// GROOVE SENSITIVITY (change live with: set <name> <value>)
	hitMs: 110,       // a nod is "locked in" if it lands within this many ms of the head's usual spot in the beat...
	hitBeat: 0.12,    // ...and within this share of a beat (whichever is smaller: tighter at faster tempos)
	hitShare: 0.65,   // share of locked-in nods where GROOVE starts (below = BALLAD)
	hitFull: 0.25,    // ...plus this much more for full GROOVE (in between = partly in the pocket)
	minNods: 5,       // nods needed (in the last 8 s) before the reading is fully trusted
	noFootMax: 0.5    // with no foot playing, a rhythmic head reaches at most this much GROOVE
};

var pitchAxis = -1, pitchSign = 1;      // -1 = learned axis (aligned frame)

function Sensor() {
	this.a = [0, 0, 1]; this.g = [0, 0, 0]; this.ang = [0, 0, 0]; this.lastT = 0; this.rate = 0; this.count = 0;
	this.down = [0, 0, 1];                 // gravity at rest (unit), in the sensor's own axes
	this.C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];   // how much it rotates about each horizontal direction
	this.axis = null;                      // learned tilt axis, orthogonal to gravity
	this.sgn = 1;                          // + = away from rest
	this.tilt = 0; this.rate1 = 0;         // tilt from rest (deg) and tilt speed (deg/s) along the axis
	this.excur = 0;                        // average tilt while moving: used to keep "away from rest" positive
	this.prevR = 0; this.prevT = 0; this.peak = 0; this.lastEvent = 0;
}
function dot(u, v) { return u[0] * v[0] + u[1] * v[1] + u[2] * v[2]; }
function cross(u, v) { return [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]; }
function unit(u) { var n = Math.sqrt(dot(u, u)); return n > 1e-9 ? [u[0] / n, u[1] / n, u[2] / n] : null; }

// one sample of the aligned frame: learn the axis, measure tilt and tilt speed (+ = away from rest)
function frame(s, dt, learnDps) {
	learnDps = learnDps || 15;
	var d = s.down, g = s.g, gd = dot(g, d);
	var h = [g[0] - gd * d[0], g[1] - gd * d[1], g[2] - gd * d[2]];     // rotation orthogonal to gravity
	var hm = Math.sqrt(dot(h, h)), k = Math.exp(-dt / 20), i, j;
	for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) s.C[i][j] = s.C[i][j] * k + (hm > learnDps ? h[i] * h[j] * dt : 0);
	if (hm > learnDps || s.axis) {
		var v = s.axis || unit(h), w = [dot(s.C[0], v), dot(s.C[1], v), dot(s.C[2], v)];   // power iteration: main axis
		w = unit(w);
		if (w) {
			var wd = dot(w, d); w = unit([w[0] - wd * d[0], w[1] - wd * d[1], w[2] - wd * d[2]]);   // keep it horizontal
			if (w && s.axis && dot(w, s.axis) < 0) w = [-w[0], -w[1], -w[2]];                        // no sign jumps
			if (w) s.axis = w;
		}
	}
	if (!s.axis) { s.rate1 = 0; s.tilt = 0; return; }
	var ax = [s.axis[0] * s.sgn, s.axis[1] * s.sgn, s.axis[2] * s.sgn];
	s.rate1 = dot(g, ax);
	// tilt: gyro integrated, gently pulled toward the tilt that gravity shows (no drift)
	var an = unit(s.a) || d;
	var accTilt = -Math.atan2(dot(cross(d, an), ax), dot(d, an)) * 180 / Math.PI;
	s.tilt = s.tilt + s.rate1 * dt;
	s.tilt += (accTilt - s.tilt) * Math.min(1, dt / 1.0);
	// keep "away from rest" positive: if the sensor mostly leaves rest in the - direction, flip it
	if (Math.abs(s.rate1) > learnDps) s.excur += (s.tilt - s.excur) * Math.min(1, dt / 4);
	if (s.excur < -Math.min(3, learnDps * 0.2)) { s.sgn = -s.sgn; s.tilt = -s.tilt; s.excur = -s.excur; s.prevR = -s.prevR; s.peak = 0; }
}

// the bottom of a + motion (head stops going down, foot lands): returns the exact time, or 0.
// "Bottom" = the moment the + speed falls back below 15% of its peak (the motion has stopped),
// found between samples, so a foot held down on the pedal (speed hovering near 0) can't delay it.
function bottom(s, t, minDps, minGap) {
	var r = s.rate1, at = 0, lim = s.peak * 0.15;
	if (r > s.peak) { s.peak = r; lim = r * 0.15; }
	if (s.peak > minDps && s.prevR > lim && r <= lim) {
		var tc = s.prevT + (t - s.prevT) * (s.prevR - lim) / (s.prevR - r);
		if (tc - s.lastEvent > minGap) { s.lastEvent = tc; at = tc; }
		s.peak = 0;
	}
	if (r < -minDps * 0.5) s.peak = 0;        // a release in between: start over
	s.prevR = r; s.prevT = t;
	return at;
}
var head = new Sensor(), foot = new Sensor();

var energy = 0, neutral = [0, 0, 0], calibrated = false;
var lastNod = 0, nods = [], prevPr = 0, prevT = 0, downPeak = 0, lastCue = -1e9, lift = 0, liftSince = 0;
var lastTap = 0, taps = [], tapTimes = [], footArmed = true;

function now() { return new Date().getTime(); }
function clamp(x, a, b) { return x < a ? a : (x > b ? b : x); }
function ema(prev, x, dt, tau) { return prev + (1 - Math.exp(-dt / tau)) * (x - prev); }
function wrap(d) { while (d > 180) d -= 360; while (d < -180) d += 360; return d; }

function store(s, addr, v) {
	var kind = addr.replace("/imu/", "");
	var axis = "XYZ".indexOf(kind.charAt(kind.length - 1));
	if (axis < 0) return false;
	var pre = kind.substring(0, kind.length - 1);
	if (pre === "A") s.a[axis] = v;
	else if (pre === "G") s.g[axis] = v;
	else if (pre === "ang") s.ang[axis] = v;
	return pre === "ang" && axis === 2;   // angZ is the last value of each imu2osc sample
}

// Bluetooth delivers readings in bunches, so arrival times jump around. The sensor itself sends one reading every
// 20 ms (50 Hz): rebuild that steady clock, never later than the arrival and never more than 80 ms behind it.
function steadyTime(s, t) {
	var step = s.rate > 5 ? 1000 / Math.round(s.rate) : 20;
	var est = s.clock ? s.clock + step : t;
	if (est > t) est = t;
	if (est < t - 80) est = t - 80;
	s.clock = est;
	return est;
}
function tick(s, t) {
	var dt = s.lastT ? (t - s.lastT) / 1000 : 0.1;
	if (dt <= 0 || dt > 0.5) dt = 0.1;
	s.lastT = t;
	s.rate = s.rate ? s.rate + 0.05 * (1 / dt - s.rate) : 1 / dt;
	s.count++;
	return dt;
}

function headSample(t) {
	var dt = tick(head, t), g = head.g;
	// movement: how much the head is rotating, smoothed
	energy = ema(energy, Math.sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]), dt, PARAMS.energyTau);
	var move = clamp((energy - PARAMS.energyFloor) / (PARAMS.energyCeil - PARAMS.energyFloor), 0, 1);
	if (!calibrated && head.count > 5 && foot.count > 5) calibrate();
	frame(head, dt);
	// pitch: + forward, - back, relative to rest
	var pitch, pr;
	if (pitchAxis < 0) { pitch = pitchSign * head.tilt; pr = pitchSign * head.rate1; }
	else { pitch = pitchSign * wrap(head.ang[pitchAxis] - neutral[pitchAxis]); pr = pitchSign * g[pitchAxis]; }
	if (pitchAxis >= 0 || pitchSign < 0) { head.rate1 = pr; }          // manual axis or flip: the detector follows it
	// groove nod: the bottom of each nod, where the head stops moving down and turns back up.
	// The exact moment is found between samples (linear interpolation), so tempo is precise even at 10 Hz.
	var tc = bottom(head, t, PARAMS.nodDps, 200);
	if (tc) {
		if (lastNod && tc - lastNod < 2500) { nods.push(tc - lastNod); if (nods.length > 3) nods.shift(); } else nods = [];
		lastNod = tc; nodTimes.push(tc); outlet(0, "nod"); outlet(1, "nod");
	}
	// cue nod: one big, fast nod
	if (PARAMS.cueOn && pitch > PARAMS.cueDeg && pr > PARAMS.cueDps && t - lastCue > PARAMS.cueGapMs) { lastCue = t; outlet(0, "cue"); outlet(1, "cue"); }
	// lift (head back and held): removed. Kept off so it can't interfere with the feel.
	if (false && pitch < -PARAMS.liftDeg) {
		if (!liftSince) liftSince = t;
		if (!lift && t - liftSince >= PARAMS.liftMs) setLift(1);
	} else {
		liftSince = 0;
		if (lift && pitch > -PARAMS.liftDeg * 0.5) setLift(0);
	}
	// feel: record head motion and, 10 times a second, measure pulse and match (see analyseFeel)
	hist.push([t, pr]);
	while (hist.length && t - hist[0][0] > 3200) hist.shift();
	if (t - lastFeel >= 100) { lastFeel = t; analyseFeel(t); }
	outlet(0, "movement", move);
	outlet(0, "pitch", pitch);
	outlet(1, "energy", move);
}

function setLift(v) { lift = v; outlet(0, "drop", v); outlet(1, "lift", v); }

// ---------- foot recorder: "record <seconds>" writes every foot reading to foot_log.csv next to the patch ----------
var rec = null, myPatcher = this.patcher, footEvent = "";
function record(sec) {
	rec = { start: now(), until: now() + (Number(sec) || 20) * 1000, rows: [] };
	post("btb_features: recording the foot for " + (Number(sec) || 20) + " s. Press the pedal on the beat.\n");
}
function saveRec() {
	var r = rec; rec = null;
	var fp = myPatcher ? String(myPatcher.filepath) : "";
	var path = fp.substring(0, fp.lastIndexOf("/") + 1) + "foot_log.csv";
	var f = new File(path, "write", "TEXT");
	if (!f.isopen) { post("btb_features: could not write " + path + "\n"); return; }
	f.eof = 0;
	f.writeline("ms,ax,ay,az,gx,gy,gz,speed_along_axis,tilt,axis_x,axis_y,axis_z,sign,event");
	for (var i = 0; i < r.rows.length; i++) f.writeline(r.rows[i]);
	f.close();
	post("btb_features: saved " + r.rows.length + " foot readings to " + path + "\n");
}

function footSample(t) {
	var dt = tick(foot, t);
	t = steadyTime(foot, t);
	frame(foot, dt, PARAMS.footLearnDps);
	// the STRIKE: the fast stroke of each press (the slow lift or settle is not the beat). The foot learns which
	// direction is fast from its own movement, then marks the beat where that fast stroke stops: the impact.
	var r = foot.rate1;
	foot.posMax = Math.max(r, (foot.posMax || 0) * 0.995);
	foot.negMax = Math.max(-r, (foot.negMax || 0) * 0.995);
	if (foot.negMax > 1.3 * foot.posMax) foot.strike = -1; else if (foot.posMax > 1.3 * foot.negMax) foot.strike = 1;
	var keep = foot.rate1; foot.rate1 = (foot.strike || 1) * r;
	var tl = bottom(foot, t, PARAMS.pressDps, PARAMS.tapGapMs);
	foot.rate1 = keep;
	outlet(0, "footpitch", foot.tilt);
	if (rec) {
		var ax = foot.axis || [0, 0, 0], r4 = function (x) { return Math.round(x * 1000) / 1000; };
		rec.rows.push([t - rec.start, r4(foot.a[0]), r4(foot.a[1]), r4(foot.a[2]), r4(foot.g[0]), r4(foot.g[1]), r4(foot.g[2]),
			r4(foot.rate1), r4(foot.tilt), r4(ax[0]), r4(ax[1]), r4(ax[2]), foot.sgn, tl ? "press@" + Math.round(tl - rec.start) : ""].join(","));
		if (t > rec.until) saveRec();
	}
	if (tl) {
		var ago = Math.max(0, t - tl);       // the foot landed this long ago (found between samples)
		t = tl;
		var d = lastTap ? t - lastTap : 0, prev = taps.length ? taps[taps.length - 1] : 0;
		if (lastTap && d < 4000) { taps.push(d); if (taps.length > 4) taps.shift(); } else taps = [];
		lastTap = t; tapTimes.push(t); if (tapTimes.length > 12) tapTimes.shift();
		outlet(0, "tap"); outlet(1, "press", ago);           // the drummer lines its beat up with this press
		// tempo, every press: this interval, if it agrees with the one before (a real change is taken after 2 presses)
		if (d >= 250 && d <= 2000 && prev && Math.abs(d / prev - 1) < 0.2) {
			var period = 0.7 * d + 0.3 * prev;
			outlet(0, "tempo", Math.round(60000 / period)); outlet(1, "bpm", 60000 / period);
			if (rec && rec.rows.length) rec.rows[rec.rows.length - 1] += " bpm=" + Math.round(60000 / period);
		}
	}
}

// the foot's beat length (ms): the mean of its last steady intervals, or 0 if it isn't steady
function footPeriod() {
	if (taps.length < 2 || now() - lastTap > 4000) return 0;
	var recent = taps.slice(-3), lo = Math.min.apply(null, recent), hi = Math.max.apply(null, recent);
	if (hi / lo > 1.5) return 0;
	var sum = 0; for (var i = 0; i < recent.length; i++) sum += recent[i];
	return sum / recent.length;
}

// FEEL: is the head moving WITH the foot (groove) or freely (ballad)?
//   ON BEAT  (main measure, needs the foot) Each head nod is placed on the foot's beat grid, measured from
//            the foot press before it. If recent nods keep landing at the same spot in the beat (or half beat),
//            the head is with the foot. How often you nod does not matter: every beat, every 2 beats,
//            twice a beat, skipping beats, all count. A steady offset (always a little late) also counts.
//            Nods landing anywhere in the beat -> ballad. No nods for a while -> ballad.
//   RHYTHM   (only when the foot is not playing) is the head moving in a repeating rhythm on its own?
//   GROOVE = on beat (or rhythm with no foot), smoothed over about a third of a second, updated 10 times a second.
// the foot's beat grid around time tn: a straight line fitted through the presses before it (up to 6),
// so one early or late press (or the sensor's 100 ms steps at 10 Hz) doesn't shift the grid. Returns [beat time, beat length].
function beatGrid(tn) {
	var end = -1, k;
	for (k = tapTimes.length - 1; k >= 0; k--) if (tapTimes[k] <= tn + 120) { end = k; break; }
	if (end < 2) return null;
	var pts = [tapTimes[end]];
	for (k = end - 1; k >= 0 && pts.length < 6; k--) {
		var d = pts[0] - tapTimes[k];
		if (d < 300 || d > 1500) break;                                     // the foot stopped or doubled up: start the grid here
		pts.unshift(tapTimes[k]);
	}
	if (pts.length < 3) return null;
	var m = pts.length, mx = (m - 1) / 2, my = 0, sxy = 0, sxx = 0;
	for (k = 0; k < m; k++) my += pts[k]; my /= m;
	for (k = 0; k < m; k++) { sxy += (k - mx) * (pts[k] - my); sxx += (k - mx) * (k - mx); }
	var P = sxy / sxx, last = my + (m - 1 - mx) * P;
	if (tn - last > 2 * P) return null;
	return [last, P];
}
var hist = [], nodTimes = [], lastFeel = 0, pulse = 0, match = 0, groove = 0;
function analyseFeel(t) {
	var N = 64, step = 50, x = [], i, j = 0, mean = 0, energyX = 0;   // resample to 20 Hz over 3.2 s
	if (hist.length < 8 || t - hist[0][0] < 2000) return;
	for (i = 0; i < N; i++) {
		var ti = t - (N - 1 - i) * step;
		while (j < hist.length - 2 && hist[j + 1][0] < ti) j++;
		var a = hist[j], b = hist[Math.min(j + 1, hist.length - 1)];
		var f = b[0] > a[0] ? Math.max(0, Math.min(1, (ti - a[0]) / (b[0] - a[0]))) : 0;
		x.push(a[1] + (b[1] - a[1]) * f);
	}
	for (i = 0; i < N; i++) mean += x[i]; mean /= N;
	for (i = 0; i < N; i++) { x[i] -= mean; energyX += x[i] * x[i]; }
	var rms = Math.sqrt(energyX / N), best = 0, bestLag = 0, r = [], lag;
	if (rms > 4) {                                   // the head is moving enough to have a rhythm
		for (lag = 0; lag <= 32; lag++) {
			var num = 0, e1 = 0, e2 = 0;
			for (i = 0; i + lag < N; i++) { num += x[i] * x[i + lag]; e1 += x[i] * x[i]; e2 += x[i + lag] * x[i + lag]; }
			r.push(num / Math.sqrt(e1 * e2 + 1e-9));
		}
		// a real pulse is a PEAK: the motion matches itself one period later, after dipping in between.
		// (A slow sway matches itself at every short shift, with no peak, so it does not count.)
		for (lag = 7; lag <= 30; lag++) {            // periods of 0.35 to 1.5 s (40 to 170 nods a minute)
			if (r[lag] > r[lag - 1] && r[lag] >= r[lag + 1] && r[lag] > best) {
				var dip = 1; for (var k = 1; k < lag; k++) dip = Math.min(dip, r[k]);
				if (r[lag] - dip < 0.4) continue;
				var den = r[lag - 1] - 2 * r[lag] + r[lag + 1];        // fine-tune the period between samples
				best = r[lag]; bestLag = lag + (den < 0 ? 0.5 * (r[lag - 1] - r[lag + 1]) / den : 0);
			}
		}
	}
	var p = Math.max(0, Math.min(1, (best - 0.2) / 0.5));        // 0.2 or less = no rhythm, 0.7 or more = clear rhythm
	pulse = pulse + (p - pulse) * 0.4;
	// on beat: where do the recent nods land in the foot's beat?
	while (nodTimes.length && t - nodTimes[0] > 8000) nodTimes.shift();
	var footOn = tapTimes.length >= 3 && t - lastTap < 3000, target;
	if (footOn) {
		// 1. find the head's usual spot in the beat (or half beat), 2. count how many nods land near it
		// grid unit: the beat, or the half beat if the head is nodding faster than the beat (on the 8ths)
		var gaps = [], fast = 0, unit = 1;
		for (i = 1; i < nodTimes.length; i++) gaps.push(nodTimes[i] - nodTimes[i - 1]);
		var fp0 = beatGrid(t);
		if (fp0) { for (i = 0; i < gaps.length; i++) if (gaps[i] < 0.75 * fp0[1]) fast++; if (gaps.length && fast / gaps.length > 0.5) unit = 2; }
		var sx = 0, sy = 0, sw = 0, n = 0, ns = [];
		for (i = 0; i < nodTimes.length; i++) {
			var tn = nodTimes[i], g = beatGrid(tn);
			if (!g) continue;
			var ph = 2 * Math.PI * unit * (tn - g[0]) / g[1];      // position within the beat (or half beat)
			var w = Math.exp(-(t - tn) / 4000);                    // recent nods count more
			sx += w * Math.cos(ph); sy += w * Math.sin(ph); sw += w; n++;
			ns.push([ph, w, g[1] / unit]);
		}
		var home = Math.atan2(sy, sx), hits = 0;
		for (i = 0; i < ns.length; i++) {
			var d = Math.abs(Math.atan2(Math.sin(ns[i][0] - home), Math.cos(ns[i][0] - home)));   // 0 to pi
			var ms = d / (2 * Math.PI) * ns[i][2];
			var win = Math.min(PARAMS.hitMs, PARAMS.hitBeat * ns[i][2]);
			hits += ns[i][1] * (ms <= win ? 1 : Math.max(0, 1 - (ms - win) / 60));   // soft edge past the window
		}
		var share = sw ? hits / sw : 0;
		if (n >= 3) match = Math.max(0, Math.min(1, (share - PARAMS.hitShare) / PARAMS.hitFull)) * Math.min(1, n / PARAMS.minNods);
		else match = match * 0.97;                               // too few nods: fade slowly, don't drop out of GROOVE
		target = match;
	} else {
		match = 0;
		target = pulse * PARAMS.noFootMax;                       // no foot: a rhythmic head leans toward groove, but only so far
	}
	groove = groove + (target - groove) * (target > groove ? 0.15 : 0.1);  // rises over about a second, falls gently
	outlet(0, "pulse", pulse); outlet(0, "match", match); outlet(0, "lock", groove);
	outlet(1, "lock", groove);
}

function anything() {
	var args = arrayfromargs(arguments), who = messagename;
	if ((who === "head" || who === "foot") && args.length >= 2) {
		var s = who === "head" ? head : foot;
		if (store(s, String(args[0]), Number(args[1]))) {
			if (who === "head") headSample(now()); else footSample(now());
		}
		return;
	}
	post("btb_features: unknown message " + who + "\n");
}

function calibrate() {
	neutral = [head.ang[0], head.ang[1], head.ang[2]];
	[head, foot].forEach(function (s) { var d = unit(s.a); if (d) s.down = d; s.tilt = 0; s.excur = 0; });
	calibrated = true; liftSince = 0;
	if (lift) setLift(0);
	post("btb_features: calibrated neutral head\n");
}
function pitchaxis(ax) { pitchAxis = "XYZ".indexOf(String(ax).toUpperCase()); }   // auto (or anything else) = learned axis
function pitchsign(v) { pitchSign = v < 0 ? -1 : 1; }
function set(name, v) { if (PARAMS.hasOwnProperty(name)) PARAMS[name] = Number(v); else post("btb_features: no setting " + name + "\n"); }
function bang() { outlet(0, "rate", "head", Math.round(head.rate)); outlet(0, "rate", "foot", Math.round(foot.rate)); }
