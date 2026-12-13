(() => {
  const lang = () => /^zh(?:-|$)/i.test(document.documentElement.lang) ? 'zh-Hans' : 'en';
  let current, player, locale;
  function chooseTrack() {
    if (player?.setOption) player.setOption('captions', 'track', {languageCode: locale});
  }
  function sync() {
    const frame = document.querySelector('#film iframe.presentation-embed, #film-stage iframe.film-frame, body > iframe.presentation-embed');
    const next = lang();
    const label = document.querySelector('[data-presentation-label]');
    if (label) label.textContent = next === 'en' ? 'Presentation' : '演示';
    if (!frame) { current = player = null; return; }
    if (frame === current && next === locale) return;
    locale = next;
    if (frame === current && player) {
      chooseTrack();
      if (player.getPlayerState && player.getPlayerState() > 0) return;
    }
    const url = new URL(frame.src);
    if (url.origin !== 'https://www.youtube-nocookie.com') return;
    const changed = current !== frame;
    if (changed) { current = frame; player = null; }
    url.searchParams.set('cc_lang_pref', next);
    url.searchParams.set('hl', next === 'en' ? 'en' : 'zh-CN');
    url.searchParams.set('enablejsapi', '1');
    url.searchParams.set('origin', location.origin);
    if (frame.src !== url.href) frame.src = url.href;
    if (!changed) return;
    const connect = () => {
      if (!frame.isConnected || frame !== current) return;
      new YT.Player(frame, {events: {
        onReady({target}) { if (frame === current) { player = target; chooseTrack(); } },
        onApiChange() { if (frame === current) chooseTrack(); }
      }});
    };
    if (window.YT?.Player) connect();
    else {
      const old = window.onYouTubeIframeAPIReady;
      window.onYouTubeIframeAPIReady = () => { old?.(); connect(); };
      if (!document.querySelector('script[src="https://www.youtube.com/iframe_api"]')) {
        const script = document.createElement('script');
        script.src = 'https://www.youtube.com/iframe_api';
        script.async = true;
        document.head.appendChild(script);
      }
    }
  }
  const watcher = new MutationObserver(sync);
  watcher.observe(document.documentElement, {attributes:true,attributeFilter:['lang']});
  const stage = document.getElementById('film-stage');
  if (stage) watcher.observe(stage, {childList:true});
  sync();
})();
