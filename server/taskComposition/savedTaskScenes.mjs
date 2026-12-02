export const sceneKey = (scene, mode) => mode === 'layout' ? String(scene.layoutId) : `${scene.layoutId}/${scene.styleId}`;
