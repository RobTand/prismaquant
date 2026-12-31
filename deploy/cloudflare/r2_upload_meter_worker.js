// Bind a private Standard bucket exclusively to this Worker. Pin the controller's
// raw Ed25519 public key in R2_CONTROLLER_PUBLIC_KEY_HEX before routing traffic.
import { DurableObject } from "cloudflare:workers";

const DOMAIN = "application/vnd.prismaquant.r2-capability.v2+json";
const ID = /^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$/;
const RATE = /^URTQ1_KA(?:0_M(?:5555|7777)|1_M(?:1111|7777)|[1-8]_M0000|[1-6]_MAAAA)$/;
const now = () => Math.floor(Date.now() / 1000);
const hexBytes = hex => Uint8Array.from(hex.match(/../g), pair => parseInt(pair, 16));
const hex = buffer => Array.from(new Uint8Array(buffer), b => b.toString(16).padStart(2, "0")).join("");
const json = body => Response.json(body, { headers: { "Cache-Control": "no-store" } });

function requireThat(condition, status = 400) {
  if (!condition) throw new Response(null, { status });
}

function integer(value) {
  requireThat(/^(0|[1-9][0-9]*)$/.test(value) && Number.isSafeInteger(Number(value)), 503);
  return Number(value);
}

// Compare exact units of 10^-13 USD. Multiply both sides by 30 for GB-month pricing.
function dollars(value) {
  requireThat(/^[0-9]+(?:\.[0-9]{1,13})?$/.test(value), 503);
  const [whole, fraction = ""] = value.split(".");
  return BigInt(whole + fraction.padEnd(13, "0"));
}

function operation(request) {
  const op = {
    "PUT /v2/upload": "PUT", "GET /v2/object": "GET", "HEAD /v2/object": "HEAD",
    "GET /v2/list": "LIST", "POST /v2/ack": "ACK", "POST /v2/reap": "REAP",
  }[request.method + " " + new URL(request.url).pathname];
  requireThat(op, 404);
  return op;
}

function controllerKey(env) {
  requireThat(/^[0-9a-f]{64}$/.test(env.R2_CONTROLLER_PUBLIC_KEY_HEX), 503);
  return crypto.subtle.importKey("raw", hexBytes(env.R2_CONTROLLER_PUBLIC_KEY_HEX), "Ed25519", false, ["verify"]);
}

function readOptions(request, op) {
  const range = request.headers.get("Range");
  if (range === null) return;
  const match = /^bytes=([0-9]+)-([0-9]+)$/.exec(range);
  requireThat(op === "GET" && match && Number.isSafeInteger(+match[2]) && +match[1] <= +match[2], 416);
  const length = +match[2] - +match[1] + 1;
  requireThat(Number.isSafeInteger(length), 416);
  return { range: { offset: +match[1], length } };
}

async function capability(request, publicKey, op) {
  const header = request.headers.get("Authorization") || "";
  const match = /^Bearer ([A-Za-z0-9_-]{1,1919})\.([0-9a-f]{128})$/.exec(header);
  requireThat(match && match[1].length % 4 !== 1, 403);
  const encoded = match[1].replaceAll("-", "+").replaceAll("_", "/");
  const raw = atob(encoded.padEnd(Math.ceil(encoded.length / 4) * 4, "="));
  requireThat(/^[\x00-\x7f]+$/.test(raw) && btoa(raw).replace(/=+$/, "") === encoded, 403);
  const pae = `DSSEv1 ${DOMAIN.length} ${DOMAIN} ${raw.length} ${raw}`;
  requireThat(await crypto.subtle.verify("Ed25519", await publicKey, hexBytes(match[2]),
                                         new TextEncoder().encode(pae)), 403);
  const doc = JSON.parse(raw);
  requireThat(doc.op === op && Number.isSafeInteger(doc.expires_utc_s), 403);
  requireThat(now() < doc.expires_utc_s, 410);
  if (op === "PUT") {
    requireThat(Object.keys(doc).length === 8 && ["candidate", "sidecar"].includes(doc.kind)
      && [doc.upload_token_id, doc.rate_label, doc.campaign_id, doc.cell_id].every(s => typeof s === "string")
      && /^[0-9a-f]{32,64}$/.test(doc.upload_token_id) && RATE.test(doc.rate_label)
      && ID.test(doc.campaign_id) && ID.test(doc.cell_id)
      && Number.isSafeInteger(doc.expected_byte_size) && doc.expected_byte_size > 0);
    requireThat(request.body && !request.headers.has("Transfer-Encoding")
      && request.headers.get("Content-Length") === String(doc.expected_byte_size)
      && /^[0-9a-f]{64}$/.test(request.headers.get("X-PQ-Wire-SHA256")));
  } else {
    requireThat(Object.keys(doc).length === 3 && typeof doc.object_key === "string"
      && /^[\x00-\x7f]{0,512}$/.test(doc.object_key)
      && Boolean(doc.object_key) === ["GET", "HEAD", "ACK"].includes(op));
  }
  return doc;
}

export class R2SpendMeterDO extends DurableObject {
  constructor(ctx, env) {
    super(ctx, env);
    this.sql = ctx.storage.sql;
    this.busy = new Set();
    this.publicKey = controllerKey(env);
    this.dailyBytes = integer(env.MAX_DAILY_UPLOAD_BYTES);
    this.dailyA = integer(env.MAX_DAILY_CLASS_A_OPS);
    this.dailyB = integer(env.MAX_DAILY_CLASS_B_OPS);
    this.dailySpend = dollars(env.MAX_DAILY_SPEND_USD);
    this.campaignBytes = integer(env.MAX_CAMPAIGN_DAILY_BYTES);
    this.campaignA = integer(env.MAX_CAMPAIGN_DAILY_CLASS_A_OPS);
    this.campaignSpend = dollars(env.MAX_CAMPAIGN_DAILY_SPEND_USD);
    this.single = integer(env.MAX_SINGLE_UPLOAD_BYTES);
    this.staging = integer(env.MAX_UNREAPED_STAGED_BYTES);
    this.ttl = integer(env.STAGING_TTL_S);
    this.maxAttempts = integer(env.MAX_UPLOAD_ATTEMPTS ?? "3");
    this.maxReads = integer(env.MAX_READS_PER_OBJECT ?? "16");
    requireThat(this.ttl > 0 && this.maxAttempts > 0, 503);
    this.sql.exec(`
      CREATE TABLE IF NOT EXISTS meter(id INTEGER PRIMARY KEY, day, uploaded, a, b, staged, peak);
      INSERT OR IGNORE INTO meter VALUES(1,-1,0,0,0,0,0);
      CREATE TABLE IF NOT EXISTS uploads(token TEXT, rate TEXT, key TEXT UNIQUE, size INTEGER,
        due INTEGER, state TEXT, PRIMARY KEY(token,rate));
      CREATE INDEX IF NOT EXISTS due_uploads ON uploads(due) WHERE due IS NOT NULL;
    `);
    ctx.storage.transactionSync(() => {
      if (!this.sql.exec("SELECT 1 FROM sqlite_master WHERE name='campaign_meter'").toArray().length) {
        this.sql.exec(`
          CREATE TABLE campaign_meter(id TEXT PRIMARY KEY, day, uploaded, a, b, staged, peak);
          INSERT INTO campaign_meter
          SELECT substr(path,1,instr(path,'/')-1),-1,0,0,0,sum(size),sum(size)
          FROM (SELECT substr(key,instr(key,'/')+1) AS path,size FROM uploads WHERE key IS NOT NULL)
          GROUP BY 1
        `);
      }
    });
    const columns = new Set(this.sql.exec("PRAGMA table_info(uploads)").toArray().map(row => row.name));
    for (const [name, spec] of Object.entries({
      digest: "TEXT", attempts: "INTEGER DEFAULT 1", receipt: "TEXT", reads: "INTEGER DEFAULT 0",
    })) {
      if (!columns.has(name)) this.sql.exec(`ALTER TABLE uploads ADD COLUMN ${name} ${spec}`);
    }
  }

  reserve(op, doc, digest, length) {
    return this.ctx.storage.transactionSync(() => {
      const stamp = now();
      const day = Math.floor(stamp / 86400);
      const size = doc?.expected_byte_size ?? 0;
      let key, prior;
      if (op === "PUT") {
        requireThat(stamp < doc.expires_utc_s, 410);
        const { kind, campaign_id, cell_id, upload_token_id, rate_label } = doc;
        key = [kind, campaign_id, cell_id, upload_token_id, rate_label].join("/");
        [prior] = this.sql.exec("SELECT * FROM uploads WHERE token=? AND rate=?", upload_token_id, rate_label).toArray();
        if (prior) {
          requireThat(!this.busy.has(key) && prior.key === key && prior.size === size &&
                      prior.digest === digest && length === String(size), 409);
          if (["ready", "acked"].includes(prior.state)) return { receipt: JSON.parse(prior.receipt) };
          requireThat(prior.state === "pending" && prior.attempts < this.maxAttempts, 409);
        }
        requireThat(length === String(size));
        requireThat(size <= this.single, 413);
      } else if (op === "GET" || op === "HEAD") {
        const [row] = this.sql.exec("SELECT reads FROM uploads WHERE key=? AND state IN ('ready','acked')",
                                    doc.object_key).toArray();
        requireThat(row, 404);
        requireThat(row.reads < this.maxReads, 429);
        this.sql.exec("UPDATE uploads SET reads=reads+1 WHERE key=?", doc.object_key);
      }
      const charge = (old, byteCap, aCap, spendCap) => {
        requireThat(day >= old.day, 503);
        const same = old.day === day;
        const uploaded = (same ? old.uploaded : 0) + size;
        const staged = old.staged + (prior ? 0 : size);
        const peak = Math.max(same ? old.peak : old.staged, staged);
        const a = (same ? old.a : 0) + Number(["PUT", "LIST"].includes(op));
        const b = (same ? old.b : 0) + Number(["GET", "HEAD"].includes(op));
        const ops = BigInt(a) * dollars("4.50") + BigInt(b) * dollars("0.36");
        const spend = 30n * (ops / 1000000n) + BigInt(peak) * (dollars("0.0185") / 1000000000n);
        requireThat(uploaded <= byteCap && a <= aCap && b <= this.dailyB
                    && staged <= this.staging && spend <= 30n * spendCap, 429);
        return [uploaded, a, b, staged, peak];
      };
      const [uploaded, a, b, staged, peak] = charge(this.sql.exec("SELECT * FROM meter").one(),
        this.dailyBytes, this.dailyA, this.dailySpend);
      const campaign = doc?.campaign_id ?? doc?.object_key?.split("/")[1];
      if (campaign) {
        const [old] = this.sql.exec("SELECT * FROM campaign_meter WHERE id=?", campaign).toArray();
        const counts = charge(old ?? { day: -1, staged: 0 }, this.campaignBytes, this.campaignA, this.campaignSpend);
        this.sql.exec("INSERT OR REPLACE INTO campaign_meter VALUES(?,?,?,?,?,?,?)", campaign, day, ...counts);
      }
      this.sql.exec("UPDATE meter SET day=?,uploaded=?,a=?,b=?,staged=?,peak=?", day, uploaded, a, b, staged, peak);
      if (op === "PUT") {
        this.sql.exec("INSERT INTO uploads(token,rate,key,size,due,state,digest) VALUES(?,?,?,?,?,'pending',?) " +
                      "ON CONFLICT(token,rate) DO UPDATE SET attempts=attempts+1",
                      doc.upload_token_id, doc.rate_label, key, size, stamp + this.ttl, digest);
      }
      return { key, meter_receipt: { utc_day: day, class_a_ops: a } };
    });
  }

  async upload(request, doc) {
    const size = doc.expected_byte_size;
    const length = request.headers.get("Content-Length");
    const digest = request.headers.get("X-PQ-Wire-SHA256");
    const { key, meter_receipt, receipt } = this.reserve("PUT", doc, digest, length);
    if (receipt) return json(receipt);
    this.busy.add(key);
    try {
      // R2 checks SHA-256 while it consumes the known-length stream. Never buffer or tee it.
      const result = await this.env.R2_STAGING.put(key, request.body, { sha256: digest, storageClass: "Standard" });
      requireThat(result.size === size && hex(result.checksums.sha256) === digest, 502);
      const saved = { object_key: key, byte_size: size, wire_sha256: digest, meter_receipt };
      this.sql.exec("UPDATE uploads SET state='ready',receipt=? WHERE key=?", JSON.stringify(saved), key);
      return json(saved);
    } finally {
      this.busy.delete(key);
    }
  }

  async read(op, key, options) {
    this.reserve(op, { object_key: key });
    const object = op === "HEAD" ? await this.env.R2_STAGING.head(key) : await this.env.R2_STAGING.get(key, options);
    requireThat(object, 404);
    const headers = new Headers({ "Cache-Control": "no-store", "Content-Length": String(object.size),
                                  "Content-Type": "application/octet-stream" });
    if (options) {
      const { offset, length } = object.range;
      headers.set("Content-Range", `bytes ${offset}-${offset + length - 1}/${object.size}`);
      headers.set("Content-Length", String(length));
    }
    return new Response(object.body ?? null, { status: options ? 206 : 200, headers });
  }

  async reap() {
    const rows = this.sql.exec("SELECT key,size FROM uploads WHERE due<=? ORDER BY due,key LIMIT 100", now()).toArray();
    const removed = [];
    for (const { key, size } of rows) {
      if (this.busy.has(key) || !this.sql.exec("SELECT 1 FROM uploads WHERE key=?", key).toArray().length) continue;
      this.busy.add(key);
      try {
        await this.env.R2_STAGING.delete(key);
        this.ctx.storage.transactionSync(() => {
          const day = Math.floor(now() / 86400);
          const removed = this.sql.exec("UPDATE uploads SET state='gone',due=NULL,key=NULL WHERE key=? " +
                                        "AND state IN ('pending','ready','acked')", key);
          if (removed.rowsWritten > 0) {
            for (const [table, id] of [["meter", 1], ["campaign_meter", key.split("/")[1]]]) {
              this.sql.exec(`UPDATE ${table} SET day=?,uploaded=0,a=0,b=0,peak=staged WHERE id=? AND day<?`, day, id, day);
              this.sql.exec(`UPDATE ${table} SET staged=staged-? WHERE id=?`, size, id);
            }
          }
        });
        removed.push(key);
      } finally {
        this.busy.delete(key);
      }
    }
    return removed;
  }

  async fetch(request) {
    try {
      const op = operation(request);
      const doc = await capability(request, this.publicKey, op);
      const options = readOptions(request, op);
      if (op === "PUT") return await this.upload(request, doc);
      if (op === "REAP") return json(await this.reap());
      if (op === "ACK") {
        const updated = this.sql.exec("UPDATE uploads SET state='acked',due=0 WHERE key=? " +
                                      "AND state IN ('ready','acked')", doc.object_key);
        requireThat(updated.rowsWritten > 0, 409);
        return new Response(null, { status: 204 });
      }
      if (op === "LIST") {
        const params = new URL(request.url).searchParams;
        const limit = params.get("limit") ?? "1000";
        const cursor = params.get("cursor") || undefined;
        requireThat([...params.keys()].every(k => ["cursor", "limit"].includes(k) && params.getAll(k).length === 1)
                    && /^[0-9]{1,4}$/.test(limit) && +limit >= 1 && +limit <= 1000
                    && (!cursor || /^[\x00-\x7f]{1,512}$/.test(cursor)));
        this.reserve("LIST");
        const page = await this.env.R2_STAGING.list({ cursor, limit: Number(limit) });
        return json({ keys: page.objects.map(o => o.key), cursor: page.truncated ? page.cursor : null });
      }
      return await this.read(op, doc.object_key, options);
    } catch (error) {
      if (error instanceof Response) return error;
      return new Response(null, { status: 502 });
    }
  }
}

function globalMeter(env) {
  return env.R2_SPEND_METER.get(env.R2_SPEND_METER.idFromName("global"));
}

export default {
  async fetch(request, env) {
    try {
      requireThat(new URL(request.url).protocol === "https:", 403);
      const op = operation(request);
      const publicKey = controllerKey(env);
      await capability(request, publicKey, op);
      readOptions(request, op);
      return await globalMeter(env).fetch(request);
    } catch (error) {
      return error instanceof Response ? error : new Response(null, { status: 403 });
    }
  },
  async scheduled(event, env) {
    await globalMeter(env).reap();
  },
};
