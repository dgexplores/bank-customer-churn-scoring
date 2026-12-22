const el = id => document.getElementById(id);
function show(title, why, next) {
  el('result').textContent = title;
  el('why').textContent = why;
  el('next').textContent = next;
  if (innerWidth < 740) document.querySelector('aside').scrollIntoView({block:'nearest'});
}
let scores;
el('age').oninput = () => el('years').value = el('age').value;
try {
  const response = await fetch('scores.json');
  if (!response.ok) throw new Error('Scores unavailable');
  scores = await response.json();
  el('go').textContent = 'Score profile';
  el('go').disabled = false;
} catch {
  el('go').textContent = 'Scores unavailable';
  show('Could not load scores', 'Check your connection and reload the page.', 'No score has been calculated.');
}
el('go').onclick = () => {
  if (!el('limit').value || !el('limit').reportValidity()) return;
  const key = ['age','products','active'].map(id => el(id).value).join('-');
  const score = scores[key] * 100;
  const limit = Number(el('limit').value);
  show(score.toFixed(2)+'% churn risk', score >= limit ? 'Flag for a retention call' : 'Below the outreach threshold',
    'Review threshold: '+limit+'%. A change in predicted risk is an association. It cannot establish that selling another product prevents churn.');
};
