let lastActiveInputElement = null;

function parseSingleSelector(sel) {
  const tagMatch = sel.match(/^[a-zA-Z0-9_-]+/);
  const tag = tagMatch ? tagMatch[0] : "";
  
  const classes = [];
  const classRegex = /\.((?:[a-zA-Z0-9_-]|\\.)+)/g;
  let match;
  while ((match = classRegex.exec(sel)) !== null) {
    classes.push(match[1]);
  }
  
  const attrs = [];
  const attrRegex = /\[.*?\]/g;
  while ((match = attrRegex.exec(sel)) !== null) {
    attrs.push(match[0]);
  }
  
  return { tag, classes, attrs };
}

function relaxSelector(fullSelector) {
  const parts = fullSelector.split(/(?:\s*>\s*|\s+)/);
  const lastPart = parts[parts.length - 1];
  
  const parsed = parseSingleSelector(lastPart);
  
  const stateWords = ['empty', 'active', 'selected', 'focused', 'disabled', 'loading', 'hidden', 'visible', 'open', 'closed', 'expanded', 'collapsed', 'valid', 'invalid', 'touched', 'dirty', 'error', 'success', 'hover', 'focus'];
  const filteredClasses = parsed.classes.filter(c => {
    const lower = c.toLowerCase();
    return !stateWords.some(word => lower.includes(word));
  });
  
  let relaxedLastPart = parsed.tag;
  if (filteredClasses.length > 0) {
    relaxedLastPart += '.' + filteredClasses.join('.');
  }
  if (parsed.attrs.length > 0) {
    relaxedLastPart += parsed.attrs.join('');
  }
  
  const prefix = fullSelector.substring(0, fullSelector.lastIndexOf(lastPart));
  return prefix + relaxedLastPart;
}

function querySelectorCaseInsensitive(selector) {
  let el = null;
  try {
    el = document.querySelector(selector);
    if (el) return el;
  } catch (e) {}

  // Fallback 1: If selector contains an unescaped '#' that is part of a class name (e.g., .class#hash)
  // we try to escape the '#' character.
  let currentSelector = selector;
  if (selector.includes('#') && !selector.startsWith('#') && !selector.includes(' #')) {
    try {
      const escapedSelector = selector.replace(/([^\\])#/g, '$1\\#');
      el = document.querySelector(escapedSelector);
      if (el) return el;
      currentSelector = escapedSelector;
    } catch (e) {}
  }

  // Fallback 2: Case-insensitive attribute selector conversion
  try {
    const attrRegex = /(\[[a-zA-Z0-9_-]+\s*[*$^~|]?=\s*(?:"[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*'|[^\]\s]+))(\s*\])/g;
    if (currentSelector.includes('[') && currentSelector.includes('=')) {
      const modifiedSelector = currentSelector.replace(attrRegex, (match, p1, p2) => {
        const trimmed = p1.trim();
        if (trimmed.endsWith(' i') || trimmed.endsWith(' s') || trimmed.endsWith(' I') || trimmed.endsWith(' S')) {
          return match;
        }
        return `${p1} i${p2}`;
      });
      
      if (modifiedSelector !== currentSelector) {
        console.log(`[LiteRT DOM Agent] Selector "${currentSelector}" failed. Retrying with case-insensitive attribute selector: "${modifiedSelector}"`);
        el = document.querySelector(modifiedSelector);
        if (el) return el;
      }
    }
  } catch (err) {
    console.warn("[LiteRT DOM Agent] Failed to parse case-insensitive selector fallback:", err);
  }

  // Fallback 3: Relaxed selector by discarding state-dependent classes (like empty, active, disabled)
  try {
    const relaxed = relaxSelector(currentSelector);
    if (relaxed !== currentSelector) {
      console.log(`[LiteRT DOM Agent] Selector "${currentSelector}" failed. Retrying with relaxed selector: "${relaxed}"`);
      el = document.querySelector(relaxed);
      if (el) return el;
      
      // Try relaxed with case-insensitive attribute selectors if it has attributes
      if (relaxed.includes('[') && relaxed.includes('=')) {
        const attrRegex = /(\[[a-zA-Z0-9_-]+\s*[*$^~|]?=\s*(?:"[^"\\]*(?:\\.[^"\\]*)*"|'[^'\\]*(?:\\.[^'\\]*)*'|[^\]\s]+))(\s*\])/g;
        const relaxedCI = relaxed.replace(attrRegex, (match, p1, p2) => {
          const trimmed = p1.trim();
          if (trimmed.endsWith(' i') || trimmed.endsWith(' s') || trimmed.endsWith(' I') || trimmed.endsWith(' S')) {
            return match;
          }
          return `${p1} i${p2}`;
        });
        if (relaxedCI !== relaxed) {
          console.log(`[LiteRT DOM Agent] Retrying relaxed selector with case-insensitive attributes: "${relaxedCI}"`);
          el = document.querySelector(relaxedCI);
          if (el) return el;
        }
      }
    }
  } catch (err) {
    console.warn("[LiteRT DOM Agent] Failed relaxed selector fallback:", err);
  }

  return el;
}

function findFallbackElement(selector, type) {
  const cleanSelector = selector.trim();
  if (!cleanSelector) return null;

  // 1. If it looks like a URL/path (for links)
  const isUrlLike = cleanSelector.startsWith('http') || cleanSelector.startsWith('/') || cleanSelector.includes('.') || cleanSelector.includes('/');
  if (isUrlLike) {
    const cleanLower = cleanSelector.toLowerCase();
    const allLinks = Array.from(document.querySelectorAll('a'));
    const matchedLink = allLinks.find(a => {
      const href = a.getAttribute('href');
      if (!href) return false;
      const absHref = new URL(href, document.baseURI).href.toLowerCase();
      return absHref === cleanLower || href.toLowerCase() === cleanLower || absHref.includes(cleanLower) || cleanLower.includes(href.toLowerCase());
    });
    if (matchedLink) return matchedLink;
  }

  // 2. Try text/label matching
  const cleanText = cleanSelector.toLowerCase().replace(/[^a-z0-9]/g, ' ').trim();
  
  if (type === 'input') {
    const inputElements = Array.from(document.querySelectorAll('input, textarea, [contenteditable="true"]'));
    if (cleanText.length > 2) {
      const selectorWords = cleanText.split(/\s+/).filter(w => w.length > 2 && w !== 'input' && w !== 'textarea' && w !== 'class');
      const matched = inputElements.find(input => {
        const placeholder = (input.getAttribute('placeholder') || "").toLowerCase();
        const label = (input.getAttribute('aria-label') || "").toLowerCase();
        const name = (input.getAttribute('name') || "").toLowerCase();
        const className = input.className.toLowerCase();
        const id = input.id.toLowerCase();
        
        return selectorWords.some(word => 
          placeholder.includes(word) || label.includes(word) || name.includes(word) || className.includes(word) || id.includes(word)
        );
      });
      if (matched) return matched;
    }
    
    // Find general chat/message input by keywords
    if (cleanText.includes('chat') || cleanText.includes('message') || cleanText.includes('input') || cleanText.includes('text')) {
      const inputKeywords = ['chat', 'message', 'text', 'input', 'comment', 'reply'];
      const matched = inputElements.find(input => {
        const placeholder = (input.getAttribute('placeholder') || "").toLowerCase().trim();
        const label = (input.getAttribute('aria-label') || "").toLowerCase().trim();
        const name = (input.getAttribute('name') || "").toLowerCase().trim();
        
        return inputKeywords.some(kw => 
          placeholder.includes(kw) || label.includes(kw) || name.includes(kw)
        );
      });
      if (matched) return matched;
    }
  } else {
    const elements = Array.from(document.querySelectorAll('button, a, img, video, audio, [role="button"], input[type="button"], input[type="submit"]'));
    if (cleanText.length > 2) {
      const selectorWords = cleanText.split(/\s+/).filter(w => w.length > 2 && w !== 'button' && w !== 'input' && w !== 'class' && w !== 'img' && w !== 'video' && w !== 'audio');
      const matched = elements.find(el => {
        const text = (el.innerText || el.textContent || "").toLowerCase();
        const label = (el.getAttribute('aria-label') || "").toLowerCase();
        const className = el.className.toLowerCase();
        const id = el.id.toLowerCase();
        const alt = (el.getAttribute('alt') || "").toLowerCase();
        const title = (el.getAttribute('title') || "").toLowerCase();
        
        return selectorWords.some(word => 
          text.includes(word) || label.includes(word) || className.includes(word) || id.includes(word) || alt.includes(word) || title.includes(word)
        );
      });
      if (matched) return matched;
    }

    // Special keywords for click actions (like send button)
    if (cleanText.includes('send') || cleanText.includes('submit') || cleanText.includes('chat') || cleanText.includes('message')) {
      const keywords = ['send', 'submit', 'chat', 'message', 'post', 'reply'];
      const matched = elements.find(el => {
        const text = (el.innerText || el.textContent || "").toLowerCase().trim();
        const label = (el.getAttribute('aria-label') || "").toLowerCase().trim();
        const val = (el.getAttribute('value') || "").toLowerCase().trim();
        
        return keywords.some(kw => 
          text === kw || label === kw || val === kw || text.includes(kw) || label.includes(kw)
        );
      });
      if (matched) return matched;
    }
  }

  return null;
}

function getRobustSelector(el) {
  const tagName = el.tagName.toLowerCase();
  const id = el.id || "";
  const className = el.className || "";
  const name = el.getAttribute('name') || "";
  const type = el.getAttribute('type') || "";

  // Helper to check if an ID looks dynamic/generated
  const isDynamicId = (idStr) => {
    if (!idStr) return false;
    if (idStr.length <= 3) return true;
    if (/-\d+$/.test(idStr) || /_\d+$/.test(idStr)) return true;
    if (/[0-9][a-fA-F0-9]{4,}/.test(idStr)) return true; // hex/random hash patterns
    if (/^(ember|react|vue|angular|__next)/i.test(idStr)) return true;
    return false;
  };

  // 1. If we have a stable ID, use it
  if (id && !isDynamicId(id)) {
    return `#${id}`;
  }

  // 2. Try using name attribute
  if (name) {
    return `${tagName}[name='${name}']`;
  }

  // 3. Try using type and class name
  let classSelector = "";
  if (className) {
    const stateWords = ['empty', 'active', 'selected', 'focused', 'disabled', 'loading', 'hidden', 'visible', 'open', 'closed', 'expanded', 'collapsed', 'valid', 'invalid', 'touched', 'dirty', 'error', 'success', 'hover', 'focus'];
    const classes = className.trim().split(/\s+/).filter(c => {
      if (!c || isDynamicId(c)) return false;
      const lower = c.toLowerCase();
      return !stateWords.some(word => lower.includes(word));
    });
    if (classes.length > 0) {
      classSelector = classes.map(c => `.${CSS.escape(c)}`).join("");
    }
  }

  // If the class is stable, use it
  if (classSelector) {
    if (type && tagName === 'input') {
      return `${tagName}[type='${type}']${classSelector}`;
    }
    return `${tagName}${classSelector}`;
  }

  // 4. Fallback to ID even if it looks dynamic, as a last resort
  if (id) {
    return `#${id}`;
  }

  // 5. Fallback to tag name
  return tagName;
}

function isElementBoilerplate(el) {
  let parent = el;
  while (parent && parent !== document.body) {
    const tagName = parent.tagName.toLowerCase();
    const id = (parent.id || "").toLowerCase();
    const className = (typeof parent.className === 'string' ? parent.className : parent.className?.baseVal || "").toLowerCase();
    
    if (
      tagName === 'nav' ||
      tagName === 'header' ||
      tagName === 'footer' ||
      tagName === 'aside' ||
      id.includes('navigation') ||
      id.includes('sidebar') ||
      id.includes('menu') ||
      id.includes('footer') ||
      id.includes('header') ||
      id.includes('mw-panel') ||
      id.includes('mw-navigation') ||
      id.includes('reflist') ||
      id.includes('references') ||
      id.includes('p-lang') ||
      id.includes('mp-lang') ||
      id.includes('mp-sister') ||
      id.includes('sister-projects') ||
      className.includes('nav') ||
      className.includes('sidebar') ||
      className.includes('menu') ||
      className.includes('footer') ||
      className.includes('header') ||
      className.includes('reflist') ||
      className.includes('references') ||
      className.includes('aside') ||
      className.includes('toc') ||
      className.includes('mw-jump-link') ||
      className.includes('interlanguage') ||
      className.includes('mw-interlanguage') ||
      className.includes('sister-project') ||
      className.includes('wikipedia-languages')
    ) {
      return true;
    }
    parent = parent.parentElement;
  }
  return false;
}

function isLayoutTable(table) {
  if (!table) return false;
  const role = table.getAttribute('role');
  if (role === 'presentation' || role === 'none') return true;
  
  const className = (table.className || "").toLowerCase();
  const id = (table.id || "").toLowerCase();

  // Overrides for definite data tables
  if (className.includes('wikitable') || className.includes('data-table') || className.includes('table-striped')) {
    return false;
  }

  // Layout boxes, panels, or Wikipedia main page boxes
  if (
    className.includes('box') ||
    className.includes('panel') ||
    className.includes('card') ||
    className.includes('layout') ||
    className.includes('nav') ||
    className.includes('sidebar') ||
    className.includes('menu') ||
    id.includes('box') ||
    id.includes('panel') ||
    id.includes('card') ||
    id.includes('layout') ||
    id.includes('nav') ||
    id.includes('sidebar') ||
    id.includes('menu') ||
    className.startsWith('mp-') ||
    id.startsWith('mp-')
  ) {
    return true;
  }
  
  if (table.querySelector('table') !== null) return true;
  
  const hasTh = table.querySelector('th') !== null;
  if (!hasTh) return true;

  // Single column tables are typically lists/layout
  let maxCellsPerRow = 0;
  const rows = table.querySelectorAll('tr');
  rows.forEach(row => {
    const cells = row.querySelectorAll('td, th');
    if (cells.length > maxCellsPerRow) {
      maxCellsPerRow = cells.length;
    }
  });
  if (maxCellsPerRow <= 1) return true;
  
  return false;
}

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
  const { type, payload } = request;
  console.log(`[LiteRT DOM Agent] Received command: ${type}`, payload);

  try {
    switch (type) {
      case 'GET_PAGE_SEGMENTS': {
        const segments = [];
        let idCounter = 0;

        // Helper to resolve URLs
        const resolveUrl = (href) => {
          if (!href || href.startsWith('#') || href.startsWith('javascript:')) return null;
          try {
            return new URL(href, document.baseURI).href;
          } catch (e) {
            return null;
          }
        };

        // 1. Metadata
        const title = document.title;
        const description = document.querySelector('meta[name="description"]')?.getAttribute('content') || "";
        const author = document.querySelector('meta[name="author"]')?.getAttribute('content') || "";
        
        // Count citations/references on the page (e.g. Wikipedia reference lists)
        let refCount = document.querySelectorAll('.references > li, .reflist li, ol.references li, [id="references"] li, [id="citations"] li').length;
        if (refCount === 0) {
          const refSection = document.querySelector('.references, .reflist, #references, #citations, .citations');
          if (refSection) {
            refCount = refSection.querySelectorAll('li').length;
          }
        }

        const metaContent = `Page Title: ${title}\nDescription: ${description}\nAuthor/Publisher: ${author}${refCount > 0 ? `\nReferences/Citations Count: ${refCount}` : ''}`;
        segments.push({
          id: `seg-${++idCounter}`,
          type: 'meta',
          content: metaContent
        });

        // 2. Headings
        document.querySelectorAll('h1, h2, h3, h4, h5, h6').forEach(h => {
          const text = h.innerText.replace(/\s+/g, ' ').trim();
          if (text.length > 1) {
            segments.push({
              id: `seg-${++idCounter}`,
              type: 'heading',
              content: `[${h.tagName.toUpperCase()}] ${text}`,
              tag: h.tagName.toLowerCase(),
              isBoilerplate: isElementBoilerplate(h),
              _el: h
            });
          }
        });

        // 3. Tables
        document.querySelectorAll('table').forEach(table => {
          if (isLayoutTable(table)) return;
          const rows = Array.from(table.querySelectorAll('tr'));
          if (rows.length === 0) return;
          const mdRows = rows.slice(0, 25).map(row => {
            const cells = Array.from(row.querySelectorAll('th, td')).map(cell => {
              const clone = cell.cloneNode(true);
              clone.querySelectorAll('script, style, noscript, iframe, link').forEach(tag => tag.remove());
              clone.querySelectorAll('a').forEach(a => {
                const url = resolveUrl(a.getAttribute('href'));
                if (url) a.textContent = `${a.textContent} [${url}]`;
              });
              return clone.innerText.replace(/\s+/g, ' ').trim();
            });
            return `| ${cells.join(' | ')} |`;
          });
          if (mdRows.length > 0) {
            const headerCellsCount = Array.from(rows[0].querySelectorAll('th, td')).length;
            const separator = `| ${Array(headerCellsCount).fill('---').join(' | ')} |`;
            mdRows.splice(1, 0, separator);
            
            if (rows.length > 25) {
              mdRows.push(`| [WARNING] Table truncated. Showing first 25 of ${rows.length} rows. |${' |'.repeat(headerCellsCount - 1)}`);
            }

            segments.push({
              id: `seg-${++idCounter}`,
              type: 'table',
              content: mdRows.join('\n'),
              isBoilerplate: isElementBoilerplate(table),
              _el: table
            });
          }
        });

        // 4. Paragraphs and List Items
        document.querySelectorAll('p, li, dd, dt, figcaption').forEach(el => {
          const closestTable = el.closest('table');
          if (closestTable && !isLayoutTable(closestTable)) return;
          
          const clone = el.cloneNode(true);
          clone.querySelectorAll('script, style, noscript, iframe, link').forEach(tag => tag.remove());
          clone.querySelectorAll('a').forEach(a => {
            const url = resolveUrl(a.getAttribute('href'));
            if (url) a.textContent = `${a.textContent} [${url}]`;
          });
          let text = clone.innerText.replace(/\s+/g, ' ').trim();
          if (text.length > 5) {
            const tagName = el.tagName.toLowerCase();
            if (tagName === 'li') {
              text = `* ${text}`;
            } else if (tagName === 'dt') {
              text = `; ${text}`;
            } else if (tagName === 'dd') {
              text = `: ${text}`;
            }

            segments.push({
              id: `seg-${++idCounter}`,
              type: 'text',
              content: text,
              isBoilerplate: isElementBoilerplate(el),
              _el: el
            });
          }
        });

        // 5. Standalone Links
        document.querySelectorAll('a').forEach(a => {
          if (a.closest('table')) return;
          const url = resolveUrl(a.getAttribute('href'));
          const text = a.innerText.replace(/\s+/g, ' ').trim();
          if (url && text.length > 2) {
            segments.push({
              id: `seg-${++idCounter}`,
              type: 'link',
              content: text,
              url: url,
              _el: a
            });
          }
        });

        // 6. Media Elements
        document.querySelectorAll('img, video, audio').forEach(el => {
          const src = resolveUrl(el.getAttribute('src') || el.getAttribute('data-src'));
          const alt = el.getAttribute('alt') || el.getAttribute('title') || "";
          if (src) {
            segments.push({
              id: `seg-${++idCounter}`,
              type: 'media',
              content: `Alt Text: "${alt}"`,
              url: src,
              _el: el
            });
          }
        });

        // 7. Interactive Elements
        document.querySelectorAll('input, button, textarea, select, [role="button"], a.cdx-button, a[class*="search-toggle" i], a[class*="search-button" i], a[class*="search-btn" i]').forEach(el => {
          try {
            const tagName = el.tagName.toLowerCase();
            const type = el.getAttribute('type') || "";
            const name = el.getAttribute('name') || "";
            const id = el.id || "";
            const className = (typeof el.className === 'string' ? el.className : el.className?.baseVal || "").toLowerCase();
            const labelAttr = el.getAttribute('aria-label') || el.getAttribute('placeholder') || "";
            
            // Allow search/text inputs or search-related toggles/buttons even if they are currently hidden or collapsed
            const isSearchOrText = (tagName === 'input' && (type === 'search' || type === 'text' || name === 'search')) ||
                                   id.includes('search') ||
                                   name.includes('search') ||
                                   className.includes('search') ||
                                   labelAttr.toLowerCase().includes('search');
            
            if (!isSearchOrText) {
              const style = window.getComputedStyle(el);
              if (style.display === 'none' || style.visibility === 'hidden') return;
              if (el.offsetWidth === 0 && el.offsetHeight === 0) return;
            }
          } catch (e) {}

          const tagName = el.tagName.toLowerCase();
          const type = el.getAttribute('type') || "";
          const name = el.getAttribute('name') || "";
          const id = el.id || "";
          const className = el.className || "";
          
          let label = el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.getAttribute('value') || el.getAttribute('title') || el.innerText || "";
          if (!label) {
            const svg = el.querySelector('svg');
            if (svg) {
              label = svg.getAttribute('aria-label') || svg.querySelector('title')?.textContent || "";
              if (!label && svg.className) {
                label = typeof svg.className === 'string' ? svg.className : (svg.className.baseVal || "");
              }
            }
          }
          
          let content = `[${tagName.toUpperCase()}]`;
          if (type) content += ` type="${type}"`;
          if (id) content += ` id="${id}"`;
          if (name) content += ` name="${name}"`;
          if (className) content += ` class="${className}"`;
          if (label) content += ` label="${label.replace(/\s+/g, ' ').trim()}"`;
          
          // Create CSS selector using robust generation logic (excludes dynamic/generated IDs)
          const selector = getRobustSelector(el);
          
          segments.push({
            id: `seg-${++idCounter}`,
            type: 'input',
            content: `${content} | CSS Selector: "${selector}"`,
            selector: selector,
            _el: el
          });
        });

        // Sort non-meta segments by document position
        const metaSegment = segments.find(s => s.type === 'meta');
        const otherSegments = segments.filter(s => s.type !== 'meta');
        
        otherSegments.sort((a, b) => {
          if (!a._el || !b._el) return 0;
          const pos = a._el.compareDocumentPosition(b._el);
          if (pos & 4) { // Node.DOCUMENT_POSITION_FOLLOWING
            return -1;
          }
          if (pos & 2) { // Node.DOCUMENT_POSITION_PRECEDING
            return 1;
          }
          return 0;
        });

        const sortedSegments = metaSegment ? [metaSegment, ...otherSegments] : otherSegments;
        sortedSegments.forEach(s => {
          delete s._el;
        });

        // Deduplicate identical segments to avoid redundancy
        const seen = new Set();
        const uniqueSegments = [];
        for (const seg of sortedSegments) {
          const key = `${seg.type}:${seg.content}:${seg.url || ''}`;
          if (!seen.has(key)) {
            seen.add(key);
            uniqueSegments.push(seg);
          }
        }

        sendResponse({ success: true, data: uniqueSegments });
        break;
      }

      case 'SCROLL_TO_TEXT': {
        const snippet = (payload?.snippet || "").trim();
        if (!snippet) {
          sendResponse({ success: false, error: "Text snippet is empty." });
          return;
        }

        const elements = Array.from(document.querySelectorAll('p, li, h1, h2, h3, h4, h5, h6, td, th, img, video, audio')).map(el => {
          let isVisible = true;
          try {
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden') {
              isVisible = false;
            } else {
              const tagName = el.tagName.toLowerCase();
              if (tagName !== 'img' && tagName !== 'video' && tagName !== 'audio') {
                if (el.offsetWidth === 0 && el.offsetHeight === 0) {
                  isVisible = false;
                }
              }
            }
          } catch (e) {
            isVisible = false;
          }
          return { element: el, isVisible };
        });
        const snippetWords = snippet.toLowerCase().split(/\s+/).filter(w => w.length > 2);
        
        const getMatchableText = (el) => {
          let text = (el.innerText || "").toLowerCase();
          const tagName = el.tagName.toLowerCase();
          if (tagName === 'img' || tagName === 'video' || tagName === 'audio') {
            const alt = (el.getAttribute('alt') || "").toLowerCase();
            const src = (el.getAttribute('src') || "").toLowerCase();
            const title = (el.getAttribute('title') || "").toLowerCase();
            text += ` ${alt} ${src} ${title}`;
          }
          return text.trim();
        };
        
        let bestTarget = null;
        let highestScore = 0;
        const matchingElements = [];
        
        for (const item of elements) {
          const el = item.element;
          const text = getMatchableText(el);
          
          // 1. Exact contiguous match (highest priority)
          if (text.includes(snippet.toLowerCase())) {
            matchingElements.push(el);
            if (!bestTarget || (!bestTarget.isVisible && item.isVisible)) {
              bestTarget = item;
              highestScore = 1000;
            }
          }
          
          // 2. Word-based coverage matching (fallback)
          if (highestScore < 1000 && snippetWords.length > 0) {
            let matchedCount = 0;
            for (const word of snippetWords) {
              if (text.includes(word)) {
                matchedCount++;
              }
            }
            
            // Require all words to match, or at least 75% for longer queries
            const threshold = snippetWords.length <= 2 ? snippetWords.length : Math.ceil(snippetWords.length * 0.75);
            if (matchedCount >= threshold && matchedCount > 0) {
              const matchRatio = matchedCount / snippetWords.length;
              const score = (matchRatio * 100) - (text.length / 50);
              
              // Boost score of visible elements to prefer them over hidden ones
              const visibilityBoost = item.isVisible ? 500 : 0;
              const finalScore = score + visibilityBoost;
              
              if (finalScore > highestScore) {
                highestScore = finalScore;
                bestTarget = item;
              }
            }
          }
        }
        
        if (bestTarget && highestScore < 1000) {
          matchingElements.push(bestTarget.element);
        }
        
        const target = bestTarget ? bestTarget.element : null;

        if (target) {
          // Check if the target is currently visible
          let isTargetVisible = bestTarget.isVisible;
          
          // Check if the element (or any of its ancestors) is fixed or sticky
          let isFixedOrSticky = false;
          let parent = target;
          while (parent && parent !== document.body) {
            try {
              const pos = window.getComputedStyle(parent).position;
              if (pos === 'fixed' || pos === 'sticky') {
                isFixedOrSticky = true;
                break;
              }
            } catch (e) {}
            parent = parent.parentElement;
          }

          // Calculate absolute offset top relative to the document
          const getAbsoluteOffsetTop = (el) => {
            let top = 0;
            let curr = el;
            while (curr) {
              top += curr.offsetTop || 0;
              curr = curr.offsetParent;
            }
            return top;
          };

          // Check if it is a header or top navigation component
          let isHeaderOrTopEl = false;
          let currEl = target;
          while (currEl && currEl !== document.body) {
            const tagName = currEl.tagName.toLowerCase();
            const className = currEl.className ? String(currEl.className).toLowerCase() : "";
            const id = currEl.id ? String(currEl.id).toLowerCase() : "";
            
            if (
              tagName === 'header' || 
              tagName === 'nav' || 
              className.includes('header') || 
              className.includes('nav') || 
              className.includes('logo') || 
              className.includes('top') || 
              className.includes('brand') || 
              className.includes('banner') ||
              id.includes('header') || 
              id.includes('nav') || 
              id.includes('logo') || 
              id.includes('top') || 
              id.includes('brand') || 
              id.includes('banner')
            ) {
              isHeaderOrTopEl = true;
              break;
            }
            currEl = currEl.parentElement;
          }

          const absTop = getAbsoluteOffsetTop(target);
          console.log("[LiteRT DOM Agent] Scroll target evaluation:", {
            isFixedOrSticky,
            absTop,
            isHeaderOrTopEl,
            isTargetVisible,
            rectTop: target.getBoundingClientRect().top,
            scrollY: window.scrollY
          });

          // If target is fixed/sticky and close to top or header/top component, OR if it is a hidden header component
          if ((isFixedOrSticky && (absTop < 350 || isHeaderOrTopEl)) || (!isTargetVisible && isHeaderOrTopEl)) {
            console.log("[LiteRT DOM Agent] Scrolling to top because target is fixed/sticky or hidden header/top component.");
            if (document.scrollingElement) {
              document.scrollingElement.scrollTo({ top: 0, behavior: 'smooth' });
            } else {
              window.scrollTo({ top: 0, behavior: 'smooth' });
            }
          } else {
            console.log("[LiteRT DOM Agent] Scrolling target into viewport center.");
            target.scrollIntoView({ behavior: 'smooth', block: 'center' });
          }
          
          // Highlight all matched elements (e.g. sticky header logo AND original header logo)
          matchingElements.forEach(el => {
            el.style.transition = 'all 0.3s ease';
            el.style.outline = '3px dashed #2563eb';
            el.style.backgroundColor = 'rgba(37, 99, 235, 0.1)';
            
            setTimeout(() => {
              el.style.outline = '';
              el.style.backgroundColor = '';
            }, 3000);
          });
          
          let elementText = target.innerText ? target.innerText.replace(/\s+/g, ' ').trim() : "";
          let contextText = `Element Text: "${elementText}"`;
          
          // If the scrolled target is a heading, gather the first subsequent paragraph for section context
          if (target.tagName.match(/^H[1-6]$/i)) {
            let sibling = target.nextElementSibling;
            while (sibling) {
              if (sibling.tagName.match(/^H[1-6]$/i)) {
                break;
              }
              const siblingText = sibling.innerText ? sibling.innerText.replace(/\s+/g, ' ').trim() : "";
              if (siblingText.length > 15) {
                contextText += `\nSection content begins with: "${siblingText.substring(0, 350)}${siblingText.length > 350 ? '...' : ''}"`;
                break;
              }
              sibling = sibling.nextElementSibling;
            }
          }
          
          sendResponse({ 
            success: true, 
            data: `Successfully scrolled to and highlighted target. ${contextText}` 
          });
        } else {
          sendResponse({ success: false, error: `Could not find any visible text matching: "${snippet}"` });
        }
        break;
      }

      case 'HIGHLIGHT_ELEMENT': {
        const selector = (payload?.selector || "").trim();
        if (!selector) {
          sendResponse({ success: false, error: "Selector is empty." });
          return;
        }

        let el = querySelectorCaseInsensitive(selector);
        let fallbackMsg = "";
        if (!el) {
          el = findFallbackElement(selector, 'highlight');
          if (el) {
            fallbackMsg = ` (found fallback element matching context of "${selector}")`;
          }
        }

        if (el) {
          let highlightTarget = el;
          if (el.tagName.toLowerCase() === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
            const label = document.querySelector(`label[for="${el.id}"]`) || el.closest('label');
            if (label) {
              console.log("[LiteRT DOM Agent] Checkbox/radio target redirected to associated label for highlighting:", label);
              highlightTarget = label;
            }
          }

          highlightTarget.scrollIntoView({ behavior: 'smooth', block: 'center' });
          highlightTarget.style.transition = 'all 0.3s ease';
          highlightTarget.style.outline = '4px solid #7c3aed';
          highlightTarget.style.backgroundColor = 'rgba(124, 58, 237, 0.15)';
          
          setTimeout(() => {
            highlightTarget.style.outline = '';
            highlightTarget.style.backgroundColor = '';
          }, 4000);

          sendResponse({ success: true, data: `Highlighted page element matching selector: "${selector}"${fallbackMsg}` });
        } else {
          sendResponse({ success: false, error: `No DOM element found matching selector: "${selector}"` });
        }
        break;
      }

      case 'CLICK_ELEMENT': {
        const selector = (payload?.selector || "").trim();
        if (!selector) {
          sendResponse({ success: false, error: "Selector is empty." });
          return;
        }

        let el = querySelectorCaseInsensitive(selector);
        let fallbackMsg = "";

        if (!el) {
          console.log(`[LiteRT DOM Agent] Selector "${selector}" not found. Trying fallbacks...`);
          
          el = findFallbackElement(selector, 'click');
          if (el) {
            fallbackMsg = ` (found fallback element matching context of "${selector}")`;
          }

          if (!el) {
            const lowerSelector = selector.toLowerCase();
            const isSearchOrSubmit = lowerSelector.includes('search') || lowerSelector.includes('submit');

            if (isSearchOrSubmit) {
            // Fallback 1: Try common search/submit selectors
            const commonSelectors = [
              'button[type="submit"]',
              'input[type="submit"]',
              'button.search',
              'button.search-submit',
              'input[type="button"][value*="Search" i]',
              'input[type="button"][value*="Go" i]',
              'button[name="search"]',
              'button[aria-label*="search" i]',
              'input[type="image"][alt*="search" i]',
              '.cdx-search-input__end-button', // Wikipedia desktop
              '.search-box-button',
              '.vector-search-box-button',
              '#searchButton',
              'button.cdx-button',
              'button'
            ];

            for (const fbSelector of commonSelectors) {
              const fbEl = document.querySelector(fbSelector);
              if (fbEl) {
                el = fbEl;
                fallbackMsg = ` (found fallback element matching "${fbSelector}")`;
                break;
              }
            }

            // Fallback 2: Submit via active or general search input
            if (!el) {
              let inputEl = lastActiveInputElement;
              if (!inputEl) {
                inputEl = document.querySelector('input[type="search"], input[name="search"], input[class*="search"], input[id*="search"]');
              }

              if (inputEl) {
                console.log("[LiteRT DOM Agent] Form submission fallback triggered on element:", inputEl);
                inputEl.scrollIntoView({ behavior: 'smooth', block: 'center' });
                inputEl.style.transition = 'all 0.3s ease';
                inputEl.style.outline = '3px solid #10b981';
                inputEl.style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
                setTimeout(() => {
                  inputEl.style.outline = '';
                  inputEl.style.backgroundColor = '';
                }, 3000);

                inputEl.focus();

                // Keyboard events
                const eventInit = { bubbles: true, cancelable: true, key: 'Enter', code: 'Enter', keyCode: 13, which: 13 };
                inputEl.dispatchEvent(new KeyboardEvent('keydown', eventInit));
                inputEl.dispatchEvent(new KeyboardEvent('keypress', eventInit));
                inputEl.dispatchEvent(new KeyboardEvent('keyup', eventInit));

                // Form submission
                if (inputEl.form) {
                  try {
                    if (typeof inputEl.form.requestSubmit === 'function') {
                      inputEl.form.requestSubmit();
                    } else {
                      inputEl.form.submit();
                    }
                  } catch (e) {
                    console.warn("[LiteRT DOM Agent] Form submit fallback failed:", e);
                  }
                }

                sendResponse({ 
                  success: true, 
                  data: `Successfully triggered search/submit by pressing Enter on input field: "${inputEl.className || inputEl.id || 'input'}"` 
                });
                return;
              }
            }
          }
        }
      }

      if (el) {
          let clickTarget = el;
          if (el.tagName.toLowerCase() === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
            const label = document.querySelector(`label[for="${el.id}"]`) || el.closest('label');
            if (label) {
              console.log("[LiteRT DOM Agent] Checkbox/radio target redirected to associated label:", label);
              clickTarget = label;
            }
          }

          // Scroll it into center first
          clickTarget.scrollIntoView({ behavior: 'smooth', block: 'center' });
          
          // Flash element visually
          clickTarget.style.transition = 'all 0.3s ease';
          clickTarget.style.outline = '3px solid #10b981'; // Green outline for clicks
          clickTarget.style.backgroundColor = 'rgba(16, 185, 129, 0.15)';
          
          setTimeout(() => {
            clickTarget.style.outline = '';
            clickTarget.style.backgroundColor = '';
          }, 3000);

          const wasChecked = el.checked;

          // Detect if this click triggers page navigation
          let isLink = false;
          let targetUrl = "";
          let curr = clickTarget;
          while (curr && curr !== document.body) {
            if (curr.tagName.toLowerCase() === 'a' && curr.getAttribute('href')) {
              isLink = true;
              targetUrl = curr.getAttribute('href');
              break;
            }
            curr = curr.parentElement;
          }

          let navigationMsg = "";
          if (isLink && targetUrl && !targetUrl.startsWith('#') && !targetUrl.startsWith('javascript:')) {
            try {
              const absoluteUrl = new URL(targetUrl, document.baseURI).href;
              navigationMsg = ` (The browser is navigating to: "${absoluteUrl}"). Please wait for the navigation to complete.`;
            } catch (e) {
              navigationMsg = ` (The browser is navigating to: "${targetUrl}"). Please wait for the navigation to complete.`;
            }
          }

          // Simulate full click sequence: mousedown -> mouseup -> click()
          // We dispatch mousedown and mouseup on the clickTarget (label or button) to trigger any frameworks,
          // then call .click() which performs the default browser action (toggling checkboxes/radios and firing the click event).
          // We do NOT dispatch a separate manual 'click' MouseEvent to avoid double-toggling.
          clickTarget.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, cancelable: true, view: window }));
          clickTarget.dispatchEvent(new MouseEvent('mouseup', { bubbles: true, cancelable: true, view: window }));
          clickTarget.click();

          // Fallback manual toggle if state didn't change (e.g. JS preventDefault on checkbox/label clicks)
          if (el.tagName.toLowerCase() === 'input' && (el.type === 'checkbox' || el.type === 'radio')) {
            if (el.checked === wasChecked) {
              console.log("[LiteRT DOM Agent] Checked state did not change. Manually toggling input state.");
              el.checked = !wasChecked;
              el.dispatchEvent(new Event('change', { bubbles: true }));
              el.dispatchEvent(new Event('input', { bubbles: true }));
            }
          }

          sendResponse({ success: true, data: `Successfully clicked element matching selector: "${selector}"${fallbackMsg}${navigationMsg}` });
        } else {
          sendResponse({ success: false, error: `No DOM element found matching selector: "${selector}"` });
        }
        break;
      }

      case 'INPUT_TEXT': {
        const selector = (payload?.selector || "").trim();
        const text = payload?.text || "";
        if (!selector) {
          sendResponse({ success: false, error: "Selector is empty." });
          return;
        }

        let el = querySelectorCaseInsensitive(selector);
        let fallbackMsg = "";
        if (!el) {
          console.log(`[LiteRT DOM Agent] Input selector "${selector}" not found. Trying fallbacks...`);
          el = findFallbackElement(selector, 'input');
          if (el) {
            fallbackMsg = ` (found fallback input matching context of "${selector}")`;
          }
        }

        if (el) {
          // Scroll and flash input field
          el.scrollIntoView({ behavior: 'smooth', block: 'center' });
          el.style.transition = 'all 0.3s ease';
          el.style.outline = '3px solid #3b82f6'; // Blue outline for inputting text
          el.style.backgroundColor = 'rgba(59, 130, 246, 0.15)';
          
          setTimeout(() => {
            el.style.outline = '';
            el.style.backgroundColor = '';
          }, 3000);

          el.focus();
          lastActiveInputElement = el;

          const tagName = el.tagName.toLowerCase();
          const isEditable = el.getAttribute('contenteditable') === 'true' || document.designMode === 'on';

          if (tagName === 'input' || tagName === 'textarea') {
            // React 16+ compatibility: call native setter directly so React registers the programmatic change.
            const prototype = tagName === 'input' ? window.HTMLInputElement.prototype : window.HTMLTextAreaElement.prototype;
            const descriptor = Object.getOwnPropertyDescriptor(prototype, 'value');
            if (descriptor && descriptor.set) {
              descriptor.set.call(el, text);
            } else {
              el.value = text;
            }
          } else if (isEditable) {
            el.innerText = text;
          } else {
            // Fallback for custom components
            el.textContent = text;
          }

          // Dispatch events for React, Vue, Angular compatibility
          el.dispatchEvent(new Event('input', { bubbles: true }));
          el.dispatchEvent(new Event('change', { bubbles: true }));

          sendResponse({ success: true, data: `Successfully typed text into element matching selector: "${selector}"${fallbackMsg}` });
        } else {
          sendResponse({ success: false, error: `No DOM element found matching selector: "${selector}"` });
        }
        break;
      }

      default:
        sendResponse({ success: false, error: `Unknown command type: ${type}` });
    }
  } catch (err) {
    console.error(`[LiteRT DOM Agent] Error processing command ${type}:`, err);
    sendResponse({ success: false, error: err.message });
  }
  return true;
});
