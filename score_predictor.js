const fs = require("fs");
const path = require("path");
function makePredictor(sources,spec) {
    const bytes = fs.readFileSync(path.join(__dirname, spec[0]+".f32"));
    const weights = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
    let cursor = 0;
    function layer(inputs, outputs) {
        const kernel = weights.subarray(cursor, cursor + inputs*outputs);
        cursor += inputs*outputs;
        const bias = weights.subarray(cursor, cursor + outputs);
        cursor += outputs;
        return values => {
            const result = bias.slice();
            for (let i=0; i<inputs; i++)
                for (let j=0; j<outputs; j++) result[j] += values[i]*kernel[i*outputs+j];
            return result;
        };
    }
    const first=layer(161,spec[1]), second=layer(spec[1],spec[2]), last=layer(spec[2],9);
    if (cursor !== weights.length) throw Error("Unexpected score predictor size");
    const clips=sources.map(source => {
        const grid=()=>Array.from({length:32},()=>Array(9).fill(0));
        const hit=grid(), velocity=grid(), offset=grid();
        for (const [s,d,,v,t] of source.rows) {
            hit[s][d]=1; velocity[s][d]=v/127; offset[s][d]=-8*t;
        }
        const mean=hit[0].map((_,d)=>hit.reduce((sum,row)=>sum+row[d],0)/32);
        return {hit,velocity,offset,mean};
    });
    const inputs=Array.from({length:32},(_,s)=>{
        const row=[];
        for (const clip of clips) {
            for (const ds of [-4,-1,0,1,4]) row.push(...clip.hit[(s+ds+32)%32]);
            row.push(...clip.velocity[s],...clip.offset[s],...clip.mean);
        }
        for(let phase=0;phase<16;phase++) row.push(Number(s%16===phase));
        return row;
    });
    const relu=x=>Math.max(0,x);
    return t=>inputs.map((row,s)=>{
        const a=(1-t)**4,b=t**4;
        const logits=last(second(first([...row,t]).map(relu)).map(relu));
        return logits.map((l,d)=>a*clips[0].hit[s][d]+b*clips[1].hit[s][d]+(1-a-b)/(1+Math.exp(-l)));
    });
}
module.exports={makePredictor};
