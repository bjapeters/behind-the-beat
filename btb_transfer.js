// Canonical TF1 LSTM weights, gate order input / candidate / forget / output.
const fs = require("fs");
const path = require("path");


function learnedScore(spec, checkpoint = "graph.f32") {
    const bytes = fs.readFileSync(path.join(__dirname, checkpoint));
    const weights = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    let cursor = 0;
    function take(size) {
        const data = weights.subarray(cursor, cursor + size);
        cursor += size;
        return data;
    }
    function layer(input, output) {
        return {kernel: take(input * output), bias: take(output)};
    }
    const references = Array.from({length:2}, () => take(256));
    const initial = layer(256,1024), cells = [layer(548,1024), layer(512,1024)];
    const projection = layer(256,27);
    if (cursor !== weights.length) throw Error("Incorrect checkpoint size");
    function dense(input, layer) {
        const result = layer.bias.slice();
        for (let i=0; i<input.length; i++) {
            const value=input[i], base=i*result.length;
            for (let j=0; j<result.length; j++) result[j]+=value*layer.kernel[base+j];
        }
        return result;
    }
    const sigmoid=x=>1/(1+Math.exp(-x));
    const dot=(x,y)=>x.reduce((sum,v,i)=>sum+v*y[i],0);
    const kit = [36,38,42,46,43,45,50,49,69];
    const clips = require("./sources.json").map((source, index) => {
        const score = Array.from({length:32}, () => new Float32Array(9));

        const events = source.rows.map(([step, drum, pitch, velocity, offset]) => {

            const voice = pitch;
            score[step][drum] = 1;

            return [step,voice,velocity/127,offset];
        });
        return {score, events};
    });
    const predict = require("./score_predictor").makePredictor(require("./sources.json"),spec);
    return function decode(amount, audition=0, target=-1, useModel=true, temperature=0, random=Math.random) {
        if (audition) return clips[audition-1].events;
        const weight = target < 0 ? amount : target;
        const score = predict ? predict(weight) : clips[0].score.map((row, step) => row.map((v, d) =>
            (1-weight)*v + weight*clips[1].score[step][d]));
        const [a,b] = references;
    const angle=Math.acos(Math.max(-1,Math.min(1,dot(a,b)/Math.sqrt(dot(a,a)*dot(b,b)))));
        const z=amount===0 ? a : amount===1 ? b : a.map((v,i)=>(Math.sin((1-amount)*angle)*v+Math.sin(amount*angle)*b[i])/Math.sin(angle));
        const state=dense(z,initial).map(Math.tanh);
        const feedback=new Float32Array(27), events=[];
        for (let s=0;s<32;s++) {
            let x=[...feedback,...z,...score[s]];
            for (let l=0;l<2;l++) {
                const base=l*512, hidden=state.subarray(base+256,base+512);
                const gates=dense(x.concat(Array.from(hidden)),cells[l]);
                for (let j=0;j<256;j++) {
                    const c=sigmoid(gates[512+j]+1)*state[base+j]+sigmoid(gates[j])*Math.tanh(gates[256+j]);
                    state[base+j]=c;
                    hidden[j]=sigmoid(gates[768+j])*Math.tanh(c);
                }
                x=Array.from(hidden);
            }
            const raw=dense(x,projection);
            for (let d=0;d<9;d++) {
                feedback[d] = temperature > 0
                    ? Number(random() < sigmoid(raw[d] / temperature))
                    : Number(raw[d] >= 0);
                feedback[9+d]=sigmoid(raw[9+d]);
                feedback[18+d]=Math.tanh(raw[18+d]);
                if (feedback[d]) {
                    const note=kit[d];
                    const velocity = useModel ? feedback[9+d] : 0.75;
                    const offset = useModel ? (-feedback[18+d]/8) * (note === 42 || note === 46 ? 1 : 0.8) : 0;
                    if (note === 38 && weight < 1) {
                        const brushHits = clips[0].events.filter(e => [37,40,100].includes(e[1]));
                        const distance = e => Math.min(Math.abs(e[0]-s),32-Math.abs(e[0]-s));
                        const closest = brushHits.reduce((a,b) => distance(a)<=distance(b)?a:b);
                        const voices = brushHits.filter(e => e[0]===closest[0]);
                        for (const e of voices) events.push([s,e[1],velocity*(1-weight),offset]);
                        if (weight>0) events.push([s,38,velocity*weight,offset]);
                    } else if (note === 69) {
                        if (weight < 1) events.push([s,70,velocity*(1-weight),offset]);
                        if (weight > 0) events.push([s,69,velocity*weight,offset]);
                    } else events.push([s,note,velocity,offset]);
                }
            }
        }
        return events;
    };
}
function decoder(index=0) {
    if(index===1) return require("./full_groovae").fullModel();
    if(index===4) return learnedScore(["current",96,64], "matched_score.f32");
    if(index===5) return learnedScore(["current",96,64], "joint_score.f32");
    if(index===3) return learnedScore(["current",96,64], "predicted_score.f32");
    const learned = learnedScore(["current",96,64]);
    if(index===0) return learned;
    if(index!==2) throw Error("Unknown model");
    const full = require("./full_groovae").fullModel();
    return (...args) => learned(...args).filter(hit => hit[1] <= 38)
        .concat(full(...args).filter(hit => hit[1] > 38))
        .sort((a,b) => a[0]-b[0]);
}
module.exports={decoder};
if (process.env.BTB_TEST !== "1") {
    const api = require("max-api");
    const models = [0,1,2,3,4,5].map(i=>decoder(i));
    let selected = 0;
    let temperature = 1.0;
    let timer = null;
    let requested = 0, audition = 0, target = -1, useModel = true;
    function request(value) {
        if (!Number.isFinite(Number(value))) return;
        requested = Math.max(0, Math.min(1, Number(value)));
        if (timer !== null) return;
        timer = setTimeout(async () => {
            timer = null;
            const amount = requested;
            try {
                const index = selected;
                const hits = (audition ? models[0] : models[index])(amount,audition,target,useModel,index !== 1 ? temperature : 0);
                await api.outlet("gvtake", amount, audition, index, ...hits.flat());
                await api.outlet("status", (useModel ? "GrooVAE on" : "GrooVAE OFF (flat, on grid)") + " · feel " + Math.round(amount * 100) + "%");
            } catch (error) {
                await api.outlet("status", "Decoder error: " + error.message);
            }
        }, 20);
    }
    api.addHandler("model", value => {
        const index=Number(value);
        if (Number.isInteger(index) && models[index]) {
            selected=index;
            request(requested);
        }
    });
    api.addHandler("variation", value => {
        const next = Number(value);
        if (!Number.isFinite(next)) return;
        temperature = Math.max(0, Math.min(1.5, next));
        request(requested);
    });
    api.addHandler("prefetch", async () => {
        if (timer !== null || audition || selected === 1 || temperature <= 0) return;
        const hits = models[selected](requested,0,target,useModel,temperature);
        await api.outlet("nexttake",requested,0,selected,...hits.flat());
    });
    api.addHandler("generate", request);
    api.addHandler("groovae", v => { useModel = Number(v) !== 0; request(requested); });
    api.addHandler("listen", v => { audition = Number(v); request(requested); });
    api.addHandler("target", v => { target = Number(v); request(requested); });
    request(0);
}
