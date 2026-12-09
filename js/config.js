// Set an explicit URL for custom domains or deployments outside GitHub Pages.
// On *.github.io the repository is inferred from the host and project path.
export const repositoryUrl = 'https://blog.phantom0174.online/petit-planet-optimizer/';

export function inferRepositoryUrl(location) {
    if (repositoryUrl) {
        return repositoryUrl;
    }
    const host = location.hostname;
    if (!host.endsWith('.github.io')) {
        return '';
    }
    const owner = host.slice(0, -'.github.io'.length);
    const path = location.pathname.split('/').filter(Boolean);
    const repository = path[0] && !path[0].endsWith('.html') ? path[0] : `${owner}.github.io`;
    return `https://github.com/${owner}/${repository}`;
}
