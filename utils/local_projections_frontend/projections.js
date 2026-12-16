const library = document.getElementById("library");
const maps = document.getElementById("maps");
const openButton = document.getElementById("open");
const status = document.getElementById("status");
const summary = document.getElementById("summary");
const channel = typeof BroadcastChannel === "function" ? new BroadcastChannel("pepspace-local-projections") : null;
let initialized = false;
let lastWrite;
let database;

function send(type, data) {
  window.parent.postMessage({isStreamlitMessage: true, type, ...data}, window.location.origin);
}

function openDatabase() {
  if (!database) {
    database = new Promise((resolve, reject) => {
      const request = indexedDB.open("pepspace-local-projections", 1);
      request.onupgradeneeded = () => {
        request.result.createObjectStore("maps", {keyPath: "id"});
        request.result.createObjectStore("summaries", {keyPath: "id"});
      };
      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => { db.close(); database = undefined; };
        resolve(db);
      };
      request.onerror = () => reject(request.error);
    }).catch(error => {
      database = undefined;
      throw error;
    });
  }
  return database;
}

async function read(store, id) {
  const db = await openDatabase();
  return new Promise((resolve, reject) => {
    const source = db.transaction(store).objectStore(store);
    const request = id === undefined ? source.getAll() : source.get(id);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function save(record) {
  status.textContent = "Saving to this browser…";
  try {
    const db = await openDatabase();
    await new Promise((resolve, reject) => {
      const transaction = db.transaction(["maps", "summaries"], "readwrite");
      transaction.oncomplete = resolve;
      transaction.onabort = () => reject(transaction.error);
      const {projection, ...description} = record;
      try {
        transaction.objectStore("maps").put({id: record.id, projection});
        transaction.objectStore("summaries").put({...description, savedAt: Date.now()});
      } catch (error) {
        transaction.abort();
        reject(error);
      }
    });
  } catch (error) {
    status.textContent = error?.name === "QuotaExceededError"
      ? "This browser is out of storage. The projection was not saved."
      : "Browser storage was unavailable. The projection was not saved.";
    return;
  }
  status.textContent = `Saved “${record.name}” in this browser.`;
  channel?.postMessage("saved");
}

function showSummary() {
  summary.textContent = maps.selectedOptions[0]?.dataset.summary || "";
}

async function refresh() {
  try {
    const records = await read("summaries");
    const selected = maps.value;
    maps.replaceChildren();
    for (const record of records.sort((a, b) => b.savedAt - a.savedAt)) {
      const option = new Option(record.name, record.id);
      option.dataset.summary = record.summary;
      maps.add(option);
    }
    if (records.some(record => record.id === selected)) maps.value = selected;
    if (!records.length) maps.add(new Option("No saved projections", ""));
    maps.disabled = openButton.disabled = !records.length;
    showSummary();
    status.textContent = "";
  } catch {
    status.textContent = "Unable to read browser storage.";
  }
}

openButton.addEventListener("click", async () => {
  openButton.disabled = true;
  const option = maps.selectedOptions[0];
  try {
    const record = await read("maps", option.value);
    if (!record || typeof record.projection !== "string") throw new Error();
    send("streamlit:setComponentValue", {dataType: "json", value: {
      event_id: `${Date.now()}-${Math.random()}`, name: option.text, projection: record.projection,
    }});
    status.textContent = "";
  } catch {
    status.textContent = "Unable to read the selected projection.";
  } finally {
    openButton.disabled = false;
  }
});

maps.addEventListener("change", showSummary);
document.getElementById("refresh").addEventListener("click", refresh);
window.addEventListener("message", event => {
  if (event.source !== window.parent || event.origin !== window.location.origin || event.data?.type !== "streamlit:render") return;
  const {args, theme} = event.data;
  document.body.style.setProperty("--text", theme?.textColor || "#172033");
  document.body.style.setProperty("--surface", theme?.backgroundColor || "#fff");
  if (args.mode === "library" && !initialized) {
    initialized = true;
    library.hidden = false;
    if (channel) channel.onmessage = refresh;
    refresh();
  }
  if (args.mode === "save" && args.record.id !== lastWrite) {
    lastWrite = args.record.id;
    save(args.record);
  }
});

new ResizeObserver(() => {
  send("streamlit:setFrameHeight", {height: Math.ceil(document.body.getBoundingClientRect().height) + 10});
}).observe(document.body);
send("streamlit:componentReady", {apiVersion: 1});
