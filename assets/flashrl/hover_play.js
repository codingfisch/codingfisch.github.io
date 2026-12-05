// Jekyll only (GitHub strips scripts and keeps the plain animation): show the still of each <picture> that has a
// reduced-motion still, and play the animation on hover (mouse) or tap (touch). Honors prefers-reduced-motion.
(function () {
  var stills = document.querySelectorAll('picture > source[media*="reduced-motion"]');
  if (!stills.length || matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  var canHover = matchMedia('(hover: hover)').matches;
  function set(box, img, play) {
    img.src = play ? img.dataset.anim : img.dataset.still;
    box.classList.toggle('playing', play);
  }
  stills.forEach(function (source) {
    var pic = source.parentNode, img = pic.querySelector('img'), details = pic.closest('details');
    img.dataset.anim = img.src;
    img.dataset.still = new URL(source.getAttribute('srcset'), document.baseURI).href;
    img.src = img.dataset.still;
    if (details) details.querySelector('summary').style.display = 'none';  // "hide animation" is for GitHub
    var box = document.createElement('span');  // positioning context for the play badge
    box.style.cssText = 'position:relative;display:inline-block;line-height:0;cursor:pointer;max-width:100%';
    var badge = document.createElement('span');
    badge.textContent = '▶';
    badge.style.cssText = 'position:absolute;right:8px;bottom:8px;padding:3px 8px;border-radius:4px;font:12px/1.4 sans-serif;'
      + 'color:#fff;background:rgba(0,0,0,.55);pointer-events:none';
    pic.parentNode.insertBefore(box, pic);
    box.append(pic, badge);
    new MutationObserver(function () {  // hide the badge while playing
      badge.style.display = box.classList.contains('playing') ? 'none' : '';
    }).observe(box, {attributes: true, attributeFilter: ['class']});
    new IntersectionObserver(function (es, obs) {  // prefetch just before the image scrolls into view
      if (es[0].isIntersecting) { new Image().src = img.dataset.anim; obs.disconnect(); }
    }, {rootMargin: '600px'}).observe(img);
    if (canHover) {
      box.addEventListener('mouseenter', function () { set(box, img, true); });
      box.addEventListener('mouseleave', function () { set(box, img, false); });
    } else {
      box.addEventListener('click', function () { set(box, img, !box.classList.contains('playing')); });
    }
  });
})();
