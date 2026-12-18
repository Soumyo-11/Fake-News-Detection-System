const form=document.getElementById("analysis-form");
const button=document.getElementById("analyze-btn");
const errorBox=document.getElementById("form-error");
const resultSection=document.getElementById("result-section");
function renderList(id,items,fallback){
 const list=document.getElementById(id); list.replaceChildren();
 const values=Array.isArray(items)&&items.length?items:[fallback];
 values.forEach(item=>{const li=document.createElement("li");li.textContent=String(item);list.appendChild(li);});
}
form.addEventListener("submit",async event=>{
 event.preventDefault(); errorBox.hidden=true;
 const payload={
  headline:document.getElementById("headline").value.trim(),
  url:document.getElementById("url").value.trim(),
  points:document.getElementById("points").value.trim()
 };
 if(!payload.headline&&!payload.url&&!payload.points){
  errorBox.textContent="Please enter a headline, URL or claims first.";errorBox.hidden=false;return;
 }
 button.disabled=true;button.textContent="Analysing...";
 try{
  const response=await fetch("/api/analyze",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(payload)});
  const data=await response.json();if(!response.ok)throw new Error(data.error||"Analysis failed.");
  document.getElementById("verdict").textContent=data.verdict||"Needs verification";
  document.getElementById("summary").textContent=data.summary||"";
  const score=Math.max(0,Math.min(100,Number(data.confidence)||0));
  document.getElementById("score").textContent=score;
  document.getElementById("score-ring").style.background=`conic-gradient(#4263eb ${score}%,#e9edff ${score}%)`;
  document.getElementById("confidence-note").textContent=data.confidence_note||"";
  const mode=document.getElementById("mode-pill");
  mode.textContent=data.mode==="gemini"?"GEMINI AI":"DEMO MODE";
  mode.classList.toggle("live",data.mode==="gemini");
  renderList("red-flags",data.red_flags,"No specific warning signs returned.");
  renderList("positive-signals",data.positive_signals,"No positive signals established.");
  renderList("checks-list",data.checks_to_make,"Compare with reliable independent sources.");
  resultSection.hidden=false;resultSection.scrollIntoView({behavior:"smooth",block:"start"});
 }catch(error){errorBox.textContent=error.message;errorBox.hidden=false;}
 finally{button.disabled=false;button.textContent="Analyse news →";}
});
