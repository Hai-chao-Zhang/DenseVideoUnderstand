/* X's media-only frames use the requested pixel width even in a narrow column. */
(() => {
  const frames = document.querySelectorAll(".video-frame");
  const fit = frame => {
    const width = frame.querySelector("[data-media-max-width]")?.dataset.mediaMaxWidth;
    if (width) frame.dataset.playerWidth = width;
    const base = Number(frame.dataset.playerWidth) || 640;
    frame.style.setProperty("--player-scale", frame.clientWidth / base);
  };
  frames.forEach(fit);
  if ("ResizeObserver" in window) {
    const observer = new ResizeObserver(entries => entries.forEach(entry => fit(entry.target)));
    frames.forEach(frame => observer.observe(frame));
  } else {
    window.addEventListener("resize", () => frames.forEach(fit));
  }

  // Initial deep links can resolve before the deferred leaderboard builds its rows.
  const mediaTarget = document.querySelector("#videos:target, #posts:target, #blog:target, #citation:target");
  if (mediaTarget) mediaTarget.scrollIntoView({block: "start", behavior: "instant"});
})();
