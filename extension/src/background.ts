/**
 * Minimal MV3 service worker: open the side panel when the action icon is clicked.
 */
chrome.sidePanel
  .setPanelBehavior({ openPanelOnActionClick: true })
  .catch((error: unknown) => {
    console.error("Failed to configure side panel behavior:", error);
  });
