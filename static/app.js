'use strict';
const find = id => document.getElementById(id);
const plot = find('plot');
const context = plot.getContext('2d');
const state = {originals: [], current: null, result: null, input: null, measurement: 0, currentHeat: null};
const fields = {
  'section': 'measured_native_section_camera_delay_amplitude',
  'detector-support': 'coherent_camera_native_intensity_field',
  'receiver': 'original_measured_pupil_intensity',
  'repeat-compound': 'compounded_native_amplitude_by_station_and_delay',
  'repeat-disagreement': 'actual_observed_repeat_variation_relative_to_signal',
  'volume-en-face': 'native_volume_projected_strength'
};

const profileKey = {
  'aline': ['sampled_native_delay_profile', 'optical_path_delay_mm', 'native_amplitude'],
  'spacing': ['actual_native_layer_spacing_profile', 'original_camera_Aline', 'optical_oneway_interface_separation_mm'],
  'ridge-slope': ['native_interface_slope_observations', 'original_camera_Aline', 'measured_optical_Aline_slope']
};

function flash(value, isError=false) {
  const notice = find('notify');
  notice.textContent = value;
  notice.classList.toggle('error', isError);
  clearTimeout(flash.timeout);
  flash.timeout = setTimeout(() => notice.textContent = '', 4600);
}

async function api(url, options) {
  const response = await fetch(url, options);
  const output = await response.json();
  if (!response.ok) throw new Error(output.error || 'The measurement request failed.');
  return output;
}

function jsonPost(url, data) {
  return api(url, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)});
}

function makeButton(label, callback, className) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  if (className) button.className = className;
  button.addEventListener('click', callback);
  return button;
}

function addOption(select, label, value) {
  const option = document.createElement('option');
  option.value = value;
  option.textContent = label;
  select.append(option);
  return option;
}

function updateLibrary() {
  const root = find('library');
  root.replaceChildren();
  for (const item of state.originals) {
    const isSelected = state.current?.original?.id === item.id;
    const title = item.title + (item.role === 'witness' ? ' · reference' : '');
    root.append(makeButton(title, () => openCase(item.id), isSelected ? 'active' : ''));
  }
}

async function refreshOriginals() {
  const response = await api('/api/originals');
  state.originals = response.originals;
  updateLibrary();
}

async function loadExamples() {
  const output = await api('/api/examples');
  for (const sample of output.examples) {
    const button = makeButton(sample.title, () => loadExample(sample.id));
    button.dataset.exampleId = sample.id;
    find('demos').append(button);
  }
}

async function loadExample(identity) {
  try {
    const {original} = await jsonPost('/api/examples/' + identity, {});
    await refreshOriginals();
    await openCase(original.id);
  } catch (error) { flash(error.message, true); }
}

function updateOperations(choose) {
  const native = state.current?.native;
  if (!native) return;
  const select = find('operations');
  if (choose) {
    select.replaceChildren();
    const groups = new Map();
    for (const option of state.current.operations.filter(info => info.available_in_original)) {
      if (!groups.has(option.group)) {
        const group = document.createElement('optgroup');
        group.label = option.group;
        groups.set(option.group, group);
        select.append(group);
      }
      addOption(groups.get(option.group), option.label, option.operation);
    }
  }
  const active = state.current.operations.find(item => item.operation === select.value);
  find('second-group').hidden = !active?.optional_second_original_kind;
  find('bin-group').hidden = active?.operation !== 'native-word';
  find('station-group').hidden = !['native-word','aline','candidates'].includes(active?.operation);
  const compare = find('second-camera');
  if (choose) {
    compare.replaceChildren();
    addOption(compare, 'Choose separate acquisition', '');
    for (const other of state.originals.filter(item => item.role === 'camera' && item.id !== state.current.original.id))
      addOption(compare, other.title, other.id);
  }
}

function renderSaved() {
  const container = find('readings');
  container.replaceChildren();
  for (const receipt of state.current.readings || []) {
    container.append(makeButton(receipt.title, async () => {
      try {
        const answer = await api('/api/readings/' + receipt.id);
        showResult(answer.calculated);
        showReadingTools(answer);
        flash('Reopened saved optical reading.');
      } catch (error) { flash(error.message, true); }
    }));
  }
}

function showReadingTools(reading) {
  state.activeReading = reading.id;
  const measurement = reading.calculated.measurement;
  const available = ['section','detector-support','receiver','volume-en-face','aline','spacing','ridge-slope','sensitivity'];
  find('reading-tools').hidden = false;
  find('reading-csv').href = '/api/readings/' + reading.id + '/table';
  find('reading-figure').hidden = !available.includes(measurement);
  find('reading-figure').href = '/api/readings/' + reading.id + '/figure?download=1';
}

function updateAssets() {
  const open = state.current.original;
  const items = state.current.native?.all_original_camera_reference_members || state.current.independent_optical_reference_members || [];
  const root = find('assets');
  const which = find('case-witness');
  root.replaceChildren();
  which.replaceChildren();
  addOption(which,'Choose an independent witness','');
  for (const related of state.originals.filter(item => item.role === 'witness'))
    addOption(which,related.title,related.id);
  for (const item of items) {
    const link = document.createElement('a');
    link.href = '/api/originals/' + open.id + '/assets/' + item.split('/').map(encodeURIComponent).join('/');
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = item;
    root.append(link);
  }
  find('witnesses').textContent = (state.current.witnesses || []).map(item => item.title).join(', ');
}

async function openCase(identity) {
  try {
    state.current = await api('/api/originals/' + identity);
    state.result = null;
    state.input = null;
    find('opening').hidden = true;
    find('case').hidden = false;
    const isCamera = Boolean(state.current.native);
    const source = state.current.original;
    find('camera-bench').hidden = !isCamera;
    find('witness-bench').hidden = isCamera;
    find('reading-tools').hidden = true;
    find('readings-block').hidden = !isCamera;
    find('raw-details').hidden = !isCamera;
    find('witness-panel').hidden = !isCamera;
    find('case-title').textContent = source.title;
    find('case-role').textContent = source.simulated ? 'Procedural teaching original' : 'Imported native original';
    find('download-original').href = '/api/originals/' + identity + '/download';
    find('export-exchange').href = '/api/originals/' + identity + '/package';
    find('case-info').textContent = isCamera
      ? state.current.native.physical_camera_geometry[0] + ' A-lines · ' + state.current.native.physical_camera_geometry[1] + ' wavelength bins · ' + source.sha256.slice(0,12)
      : 'Independent optical witness · ' + source.sha256.slice(0,12);
    updateLibrary();
    updateAssets();
    renderSaved();
    if (!isCamera) {
      find('witness-result').textContent='';
      const list=find('witness-operation');
      list.replaceChildren();
      for (const task of state.current.independent_witness_operations)
        addOption(list,task.replaceAll('-',' '),task);
    }
    if (isCamera) {
      const native = state.current.native;
      find('station').max = native.physical_camera_geometry[0] - 1;
      find('station').value = Math.floor(native.physical_camera_geometry[0] / 2);
      find('detector-column').max = native.physical_camera_geometry[1] - 1;
      find('detector-column').value = Math.floor(native.physical_camera_geometry[1] / 2);
      find('settings').value = '{}';
      find('reading-name').value = '';
      updateOperations(true);
      await calculate();
    }
  } catch (error) { flash(error.message, true); }
}

function selectedSettings() {
  const advanced = JSON.parse(find('settings').value);
  if (!advanced || Array.isArray(advanced) || typeof advanced !== 'object') throw new Error('Settings must be a JSON object.');
  const operation = find('operations').value;
  const controls = {...advanced};
  if (!find('station-group').hidden) controls.Aline_station = Number(find('station').value);
  if (!find('bin-group').hidden) controls.native_spectral_channel = Number(find('detector-column').value);
  const secondary = find('second-group').hidden ? null : find('second-camera').value;
  if (secondary === '') throw new Error('Choose a separately acquired comparison camera original.');
  return {operation, controls, secondary};
}

async function calculate() {
  const serial = ++state.measurement;
  const camera = state.current.original.id;
  try {
    const payload = selectedSettings();
    find('measure-button').disabled = true;
    const output = await jsonPost('/api/originals/' + camera + '/measure', payload);
    if (serial === state.measurement && camera === state.current.original.id) {
      state.input = payload;
      showResult(output);
    }
  } catch (error) { if (serial === state.measurement) flash(error.message, true); }
  finally { if (serial === state.measurement) find('measure-button').disabled = false; }
}

function formatNumber(value) {
  if (typeof value !== 'number') return String(value);
  if (Number.isInteger(value)) return String(value);
  if (Math.abs(value) < .0001 && value !== 0) return value.toExponential(3);
  return value.toFixed(5).replace(/0+$/,'').replace(/\.$/,'');
}

function friendly(key) {
  return key.replaceAll('_',' ').replace(/^actual /,'').replace(/^native /,'').replace(/^original /,'');
}

function paintHeat(values, admitted, config) {
  if (!values.length || !values[0].length) return false;
  const height = values.length;
  const width = values[0].length;
  const crop = {left:61, top:19, width:plot.width-85, height:plot.height-61};
  context.fillStyle='#142c24';
  context.fillRect(0,0,plot.width,plot.height);
  const raw = document.createElement('canvas');
  raw.width = width;
  raw.height = height;
  const sample = raw.getContext('2d');
  const rgba = sample.createImageData(width,height);
  let peak = 0;
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    if (admitted?.[y]?.[x] !== false && Number.isFinite(values[y][x])) peak = Math.max(peak, values[y][x]);
  }
  for (let y=0;y<height;y++) for (let x=0;x<width;x++) {
    const index = (y*width+x)*4;
    if (admitted?.[y]?.[x] === false || !Number.isFinite(values[y][x])) {
      rgba.data.set((x+y)%2===0 ? [42,51,46,255] : [63,70,64,255],index);
      continue;
    }
    const ratio = values[y][x] / Math.max(peak,1e-10);
    const power = config.linear ? ratio : Math.log1p(15*ratio) / Math.log(16);
    rgba.data.set([Math.round(19+224*power),Math.round(52+159*power),Math.round(44+89*power),255], index);
  }
  sample.putImageData(rgba,0,0);
  context.imageSmoothingEnabled = false;
  context.drawImage(raw,crop.left,crop.top,crop.width,crop.height);
  context.strokeStyle='#86a392';
  context.strokeRect(crop.left,crop.top,crop.width,crop.height);
  context.font='12px monospace';
  context.fillStyle='#d3dece';
  const captions = config.axis;
  for (let tick=0;tick<=5;tick++) {
    const vertical = crop.top + crop.height*tick/5;
    const value = captions[0]+(captions[1]-captions[0])*tick/5;
    context.fillText(formatNumber(Math.round(value*1000)/1000),5,vertical+4);
    const horiz = crop.left+crop.width*tick/5;
    const line = config.start+(width-1)*tick/5;
    context.fillText(String(Math.round(line)),horiz-6,plot.height-23);
  }
  context.fillStyle='#a8c7b4';
  context.fillText(config.xTitle || 'Original A-line station',crop.left+crop.width/2-74,plot.height-6);
  if (config.canPick) state.currentHeat = {crop, width, start:config.start};
  return true;
}

function paintSparseVolume(values, valid, data) {
  const x = data.actual_original_projection_axis_x_start_mm;
  const y = data.actual_original_projection_axis_y_in_spectral_stage_mm;
  const pitch = data.original_spectral_optical_projection_x_spacing_mm;
  const area = {left:66, top:26, width:plot.width-101, height:plot.height-74};
  const count = values[0].length;
  const span = Math.max(1e-10,y.at(-1)-y[0]);
  const measuredPitch = y.slice(1).map((value,index)=>value-y[index]);
  const band = Math.min(28,Math.max(3,measuredPitch.length ? Math.min(...measuredPitch)/span*area.height*.62 : 20));
  context.fillStyle='#142c24';
  context.fillRect(0,0,plot.width,plot.height);
  const supported=values.flatMap((row,iy)=>row.filter((_,ix)=>valid[iy][ix]));
  const max=supported.reduce((largest, value)=>Math.max(largest,value),1e-10);
  for(let iy=0;iy<values.length;iy++){
    const h=area.top+(y[iy]-y[0])*area.height/span;
    for(let ix=0;ix<count;ix++){
      const power=Math.log1p(18*values[iy][ix]/max)/Math.log(19);
      context.fillStyle=valid[iy][ix] ? 'rgb('+Math.round(16+223*power)+','+Math.round(46+152*power)+','+Math.round(37+94*power)+')' : '#627668';
      context.fillRect(area.left+ix*area.width/count,h-band/2,area.width/count+1,band);
    }
  }
  context.fillStyle='#d3dece';
  context.strokeStyle='#88ab94';
  context.font='12px monospace';
  context.strokeRect(area.left,area.top,area.width,area.height);
  for(let index=0;index<y.length;index++){
    if(y.length>10 && index%Math.ceil(y.length/10) !== 0) continue;
    const h=area.top+(y[index]-y[0])*area.height/span;
    context.fillText(formatNumber(y[index]),10,h+4);
  }
  for(let index=0;index<=5;index++){
    const at=index*(count-1)/5;
    context.fillText(formatNumber(x+at*pitch),area.left+index*area.width/5-9,plot.height-23);
  }
  context.fillText('Measured specimen X / mm',area.left+area.width/2-90,plot.height-5);
  context.fillText('Y / mm',9,15);
  return true;
}

function paintProfile(points, xTitle, yTitle) {
  const usable = points.filter(value => Number.isFinite(value[0]) && Number.isFinite(value[1]));
  if (usable.length < 2) return false;
  const xs = usable.map(value => value[0]);
  const ys = usable.map(value => value[1]);
  const xBounds = [Math.min(...xs), Math.max(...xs)];
  const yBounds = [Math.min(...ys), Math.max(...ys)];
  if (yBounds[0] === yBounds[1]) yBounds[1] += 1e-8;
  if (xBounds[0] === xBounds[1]) return false;
  const left=70, top=22, dx=plot.width-93, dy=plot.height-68;
  context.fillStyle='#142c24';
  context.fillRect(0,0,plot.width,plot.height);
  context.font='11px monospace';
  for (let tick=0;tick<=5;tick++) {
    const y=top+dy*tick/5;
    context.strokeStyle='#355749';
    context.beginPath(); context.moveTo(left,y); context.lineTo(left+dx,y); context.stroke();
    context.fillStyle='#c7ddca';
    const value = yBounds[1]-(yBounds[1]-yBounds[0])*tick/5;
    context.fillText(formatNumber(value),4,y+3);
    const xv = xBounds[0]+(xBounds[1]-xBounds[0])*tick/5;
    context.fillText(formatNumber(xv),left+dx*tick/5-10,top+dy+18);
  }
  context.strokeStyle='#e8b784';
  context.lineWidth=2;
  context.beginPath();
  let broken=true;
  for (const [a,b] of points) {
    if (!Number.isFinite(a) || !Number.isFinite(b)) { broken=true; continue; }
    const x = left+dx*(a-xBounds[0])/(xBounds[1]-xBounds[0]);
    const y = top+dy*(yBounds[1]-b)/(yBounds[1]-yBounds[0]);
    if (broken) context.moveTo(x,y); else context.lineTo(x,y);
    broken=false;
  }
  context.stroke();
  context.lineWidth=1;
  context.fillText(xTitle,left+dx/2-60,plot.height-8);
  context.fillText(yTitle,left,13);
  return true;
}

function findTable(data) {
  const entries = Object.entries(data);
  const arrays = entries.filter(([,value]) => Array.isArray(value) && value.length && value[0] && !Array.isArray(value[0]) && typeof value[0] === 'object');
  if (arrays.length) return arrays[0][1];
  const simple = entries.filter(([,value]) => ['boolean','string','number'].includes(typeof value) || value === null);
  if (simple.length) return simple.map(([key,value]) => ({observation:friendly(key),value}));
  return [];
}

function paintTable(data) {
  const rows = findTable(data).slice(0,230);
  if (!rows.length) return false;
  const keys = [...new Set(rows.flatMap(row => Object.keys(row)))].slice(0,10);
  const table = find('observation-table');
  table.replaceChildren();
  const head = document.createElement('thead');
  const header = document.createElement('tr');
  for (const key of keys) {
    const label = document.createElement('th');
    label.textContent = friendly(key);
    header.append(label);
  }
  head.append(header);
  const body = document.createElement('tbody');
  for (const row of rows) {
    const record = document.createElement('tr');
    for (const key of keys) {
      const cell = document.createElement('td');
      const value = row[key];
      if (value === null || value === undefined) cell.textContent = '—';
      else if (typeof value === 'object') cell.textContent = JSON.stringify(value).slice(0,70);
      else cell.textContent = formatNumber(value);
      record.append(cell);
    }
    body.append(record);
  }
  table.append(head,body);
  return true;
}

function showResult(result) {
  state.result = result;
  state.currentHeat = null;
  const data = result.optical_observation;
  find('figure-title').textContent = result.measurement_label;
  find('figure-unit').textContent = result.measurement === 'section' ? 'One-way optical delay / mm' : '';
  find('raw-data').textContent = JSON.stringify(data,null,2);
  const metrics = find('quick-metrics');
  metrics.replaceChildren();
  for (const [key,value] of Object.entries(data).filter(([,value]) => typeof value==='number' || typeof value==='boolean').slice(0,4)) {
    const item = document.createElement('span');
    item.textContent = friendly(key) + ' · ' + formatNumber(value);
    metrics.append(item);
  }
  let chart = false;
  const heat = data[fields[result.measurement]];
  if (heat) {
    const axis = data.sampled_one_way_optical_delay_axis_mm || data.physical_optical_delay_axes_mm || data.actual_observed_native_repeat_delay_axes_mm;
    const receiver = data.physical_angle_to_original_receiver_observations;
    const volume = data.actual_original_projection_axis_y_in_spectral_stage_mm;
    const chosen = receiver ? [receiver[0].actual_independent_aperture_angle_degrees,receiver.at(-1).actual_independent_aperture_angle_degrees] : [0,heat.length-1];
    if (!volume) chart=paintHeat(heat,data.measured_only_pixels || data.repeat_camera_evidence_mask,{axis:axis ? [axis[0],axis.at(-1)] : chosen,
                    start:data.first_original_Aline_index || 0,linear:!axis,canPick:['section','detector-support','receiver'].includes(result.measurement)});
    if (volume) chart=paintSparseVolume(heat,data.measured_only_pixels,data);
  } else if (profileKey[result.measurement]) {
    const [name,x,y] = profileKey[result.measurement];
    chart=paintProfile(data[name].map(row => [row[x],row[y]]),friendly(x),friendly(y));
  } else if (result.measurement === 'sensitivity') {
    chart=paintProfile(data.measured_optical_sensitivity_curve,'One-way delay / mm','Measured sensitivity');
  }
  const table = !chart && paintTable(data);
  plot.hidden=!chart;
  find('table-wrap').hidden=!table;
  find('empty-plot').hidden=chart || table;
  find('empty-plot').textContent='Reopen the measurement data to inspect this original observation.';
}

plot.addEventListener('click', event => {
  if (!state.currentHeat) return;
  const rectangle = plot.getBoundingClientRect();
  const x = (event.clientX-rectangle.left)*plot.width/rectangle.width;
  const heat = state.currentHeat;
  const fraction = (x-heat.crop.left)/heat.crop.width;
  if (fraction < 0 || fraction > 1) return;
  find('station').value = heat.start+Math.min(heat.width-1,Math.floor(fraction*heat.width));
  find('operations').value = 'aline';
  updateOperations(false);
  calculate();
});

find('measure').addEventListener('submit', event => {event.preventDefault(); calculate();});
find('operations').addEventListener('change', () => updateOperations(false));
find('quick-open').addEventListener('click', () => loadExample('layered'));
find('verify-original').addEventListener('click', async () => {
  try {
    const result=await api('/api/originals/'+state.current.original.id+'/verify');
    flash(result.verified_native_optical_original_members.length+' original files and '+result.verified_retained_native_optical_readings.length+' saved readings verified.');
  } catch(error) {flash(error.message,true);}
});

find('source-form').addEventListener('submit', async event => {
  event.preventDefault();
  try {
    const data = new FormData();
    data.append('archive', find('source-file').files[0]);
    data.append('role', find('witness-mode').checked ? 'witness' : 'camera');
    const result = await api('/api/originals',{method:'POST',body:data});
    find('source-form').reset();
    await refreshOriginals();
    await openCase(result.original.id);
    flash(result.created ? 'Original retained.' : 'Exact original was already retained.');
  } catch (error) { flash(error.message,true); }
});

find('inspect-original').addEventListener('click', async () => {
  try {
    const original=find('source-file').files[0];
    if (!original) throw new Error('Choose an original optical ZIP.');
    const data=new FormData();
    data.append('archive',original);
    data.append('role',find('witness-mode').checked ? 'witness' : 'camera');
    const result=await api('/api/originals/check',{method:'POST',body:data});
    const observed=result.native_camera_qualified_original_Aline_count;
    flash(observed===undefined ? 'Exact independent witness checked.' : observed+' native A-lines qualified on this original.');
  } catch(error) {flash(error.message,true);}
});

find('save').addEventListener('submit', async event => {
  event.preventDefault();
  try {
    const payload = selectedSettings();
    const camera = state.current.original.id;
    const data = await jsonPost('/api/originals/' + camera + '/readings',{...payload,title:find('reading-name').value});
    if (state.current.original.id !== camera) return;
    state.current = await api('/api/originals/' + camera);
    renderSaved();
    showResult(data.reading.calculated);
    showReadingTools(data.reading);
    flash(data.created ? 'Reading retained with its original.' : 'Reopened matching saved reading.');
  } catch (error) { flash(error.message,true); }
});

find('witness-measure').addEventListener('submit',async event => {
  event.preventDefault();
  try {
    const input={operation:find('witness-operation').value,controls:JSON.parse(find('witness-settings').value)};
    const result=await jsonPost('/api/witnesses/'+state.current.original.id+'/measure',input);
    find('witness-result').textContent=JSON.stringify(result.result,null,2);
  } catch (error) {flash(error.message,true);}
});

find('verify-reading').addEventListener('click',async () => {
  try {
    const result=await jsonPost('/api/readings/'+state.activeReading+'/verify',{});
    flash(result.exact_conserved_evidence_and_result_fields
          ? 'Replayed exact source and conserved measurement fields.'
          : result.actual_saved_optical_reading_replay_mismatch_count+' saved fields changed on replay.',
          !result.exact_conserved_evidence_and_result_fields);
  } catch (error) {flash(error.message,true);}
});

async function transfer(check) {
  try {
    const selected = find('exchange-file').files[0];
    if (!selected) throw new Error('Choose a portable case ZIP.');
    const contents = new FormData();
    contents.append('archive',selected);
    const result = await api('/api/packages' + (check ? '/check' : ''),{method:'POST',body:contents});
    if (check) flash('Verified ' + result.exact_reopened_original_package_count + ' exact original package(s).');
    else {
      await refreshOriginals();
      await openCase(result.archived_original_primary_camera);
      flash('Portable optical case restored.');
    }
  } catch (error) { flash(error.message,true); }
}

find('exchange-form').addEventListener('submit',event => {event.preventDefault(); transfer(false);});
find('check-exchange').addEventListener('click', () => transfer(true));
find('associate-witness').addEventListener('click', async () => {
  try {
    const camera = state.current.original.id;
    const result = await jsonPost('/api/originals/' + camera + '/witnesses',{witness:find('case-witness').value});
    if (camera !== state.current.original.id) return;
    state.current.witnesses = result.witnesses;
    updateAssets();
    flash('Independent optical witness associated.');
  } catch (error) { flash(error.message,true); }
});

Promise.allSettled([refreshOriginals(), loadExamples(), api('/health').then(value => {
  find('health').textContent = 'Local engine ' + value.engine;
  find('health').classList.add('good');
})]).then(results => {
  const rejected = results.find(result => result.status === 'rejected');
  if (rejected) flash(rejected.reason.message,true);
});
