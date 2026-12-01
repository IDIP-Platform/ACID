window.MathJax = {
  tex: {
    inlineMath: [["\\(", "\\)"]],
    displayMath: [["\\[", "\\]"]],
    processEscapes: true,
    processEnvironments: true,
  },
  options: {
    ignoreHtmlClass: ".*|",
    processHtmlClass: "arithmatex",
  },
};

// Re-render math after instant navigation, once initial typesetting is ready.
document$.subscribe(() => {
  const mathjax = window.MathJax;

  if (!mathjax.typesetPromise) return;

  mathjax.startup.promise = mathjax.startup.promise
    .then(() => {
      const elements = [...document.querySelectorAll(".arithmatex")].filter(
        (element) => !element.querySelector("mjx-container"),
      );

      if (!elements.length) return;

      mathjax.startup.output.clearCache();
      mathjax.typesetClear();
      mathjax.texReset();
      return mathjax.typesetPromise(elements);
    })
    .catch((error) => {
      console.error("MathJax typesetting failed:", error);
    });
});
