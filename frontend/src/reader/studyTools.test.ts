import assert from "node:assert/strict";
import {test} from "node:test";
import {urduAction, recordingUrl} from "./studyTools.ts";

test("zero-padded ayah audio follows the EveryAyah naming scheme", ()=>{
  assert.equal(recordingUrl("Alafasy_128kbps",1,1),"https://everyayah.com/data/Alafasy_128kbps/001001.mp3");
  assert.ok(recordingUrl("Husary_128kbps",2,255).endsWith("/002255.mp3"));
});
test("Urdu actions require a supported phrase or a valid Surah",()=>{
  assert.equal(urduAction("سورہ ۱۱۲"),"surah:112");
  assert.equal(urduAction("اگلی آیت"),"next");
  assert.equal(urduAction("دہرائیں"),"repeat");
  for(const bad of ["سورہ ۰","سورہ 115","نہ چلاؤ","constructor",""])assert.equal(urduAction(bad),null);
});
