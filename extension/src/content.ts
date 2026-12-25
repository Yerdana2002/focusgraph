chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type === "EXTRACT_PAGE_CONTEXT") {
    sendResponse({
      url: window.location.href,
      title: document.title,
      selectedText: window.getSelection()?.toString().trim() || "",
    });
  }
});
