const API_BASE = "http://127.0.0.1:7420";

chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({
    id: "focusgraph-capture-selection",
    title: "Save Selection to FocusGraph (Importance 3)",
    contexts: ["selection"],
  });
  chrome.contextMenus.create({
    id: "focusgraph-open-sidepanel",
    title: "Open FocusGraph Side Panel",
    contexts: ["all"],
  });
});

chrome.contextMenus.onClicked.addListener(async (info, tab) => {
  if (info.menuItemId === "focusgraph-open-sidepanel" && tab?.windowId !== undefined) {
    try {
      await chrome.sidePanel.open({ windowId: tab.windowId });
    } catch {
      // ignore
    }
    return;
  }

  if (info.menuItemId === "focusgraph-capture-selection" && info.selectionText) {
    try {
      await fetch(`${API_BASE}/api/captures`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          raw_text: info.selectionText.slice(0, 500),
          selected_quote: info.selectionText,
          source_url: info.pageUrl || tab?.url || "",
          source_title: tab?.title || "",
          user_importance: 3,
          capture_kind: "aha",
        }),
      });
    } catch {
      // Backend might be offline; silent fail during focus block
    }
  }
});
