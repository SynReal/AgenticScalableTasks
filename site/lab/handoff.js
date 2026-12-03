// Presentation beats, not simulated compute times. Media loading and scene
// assembly run in parallel; neither beat is a validation result.
import {createFlights} from './data-flight.js';
const GENERATION_SPIN_MS = 1450, EXECUTOR_MS = 2450;
export function beginHandoff() {
  const root = document.getElementById('handoff');
  if (!root) return null;
  const text = id => document.getElementById(id).selectedOptions[0].textContent;
  root.querySelector('#flow-instruction').textContent = `Move ${text('pick-word')} to ${text('place-word')}.`;
  const status = root.querySelector('#flow-status');
  const set = (stage, label) => { root.dataset.stage = stage; status.textContent = label; };
  set('generate', 'Awaiting record');
  const motion = matchMedia('(prefers-reduced-motion: reduce)');
  const flights=createFlights(motion);delete root.dataset.spinning;
  root.style.setProperty('--generation-ms', `${GENERATION_SPIN_MS}ms`);
  root.style.setProperty('--executor-ms', `${EXECUTOR_MS}ms`);
  let skip = null;
  function beat(ms) {
    if (motion.matches) return Promise.resolve();
    return new Promise(resolve => {
      const finish = () => {
        clearTimeout(timer); motion.removeEventListener('change', finish); skip = null; resolve();
      };
      const timer = setTimeout(finish, ms);
      skip = finish; motion.addEventListener('change', finish);
    });
  }
  const intro = flights.input().then(() => {
    if(root.dataset.stage!=='generate')return;
    root.dataset.spinning='';return beat(GENERATION_SPIN_MS);
  }).then(() => {
    if (root.dataset.stage === 'generate') set('assets', 'Preparing scenes');
  });
  return {
    intro,
    handoff() { set('handoff', 'Reading bindings'); return beat(EXECUTOR_MS); },
    receiveRecord() { set('record', 'Writing task record'); return flights.record(); },
    publishScenes() { return flights.output(); },
    ready() { set('ready', 'Ready to replay'); },
    fail(label = 'Replay unavailable') { flights.cancel(); set('error', label); skip?.(); }
  };
}
