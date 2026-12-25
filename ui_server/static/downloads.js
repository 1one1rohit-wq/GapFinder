// Downloads never navigate the audit document or change its run/SSE state.
async function download(url, name, button) {
  if (button && button.disabled) return;
  const status = document.getElementById("download-status");
  const announce = message => {
    if (status) { status.style.display = ""; status.textContent = message; }
  };
  let objectUrl, anchor;
  if (button) button.disabled = true;
  announce("Preparing download…");
  try {
    const response = await fetch(url, {cache: "no-store"});
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const blob = await response.blob();
    objectUrl = URL.createObjectURL(blob);
    anchor = document.createElement("a");
    anchor.href = objectUrl;
    anchor.download = name;
    anchor.hidden = true;
    document.body.appendChild(anchor);
    anchor.click();
    announce("Download ready.");
  } catch (error) {
    announce(`Download failed: ${error.message || error}. Please try again.`);
  } finally {
    if (anchor) anchor.remove();
    // Defer revocation so the browser has time to start consuming the Blob.
    if (objectUrl) setTimeout(() => URL.revokeObjectURL(objectUrl), 60000);
    if (button) button.disabled = false;
  }
}
