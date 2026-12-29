// Preserve the entire Tanzil file, including its attribution and license block.
import { createHash } from "node:crypto";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
const source = readFileSync(new URL("../tanzil_uthmani_v1.1.txt.txt", import.meta.url));
const hash = createHash("sha256").update(source).digest("hex");
if (hash !== "aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf")
  throw Error("Unexpected Tanzil text. Restore the original source before building.");
mkdirSync(new URL("./public/", import.meta.url), {recursive:true});
writeFileSync(new URL("./public/tanzil-aa0bf927.txt", import.meta.url), source);
